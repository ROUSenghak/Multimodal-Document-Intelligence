"""fiscal_dev_v1 analysis: per workflow accuracy, period errors, controls, uncertainty, latency, tokens, cost; C5/C6 strata."""
import hashlib, json, math, re, sys
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path("/home/onyxia/work/Multimodal-Document-Intelligence")
RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "experiments/runs/fiscal_dev/run.jsonl"
spec = json.loads((REPO / "experiments/specs/fiscal_dev_v1.json").read_text())
live = json.loads((REPO / "experiments/specs/perf_live_v1.json").read_text())["scoring"]["tatdqa_dev"]


def frozen(path, cid, h):
    src = "".join(next(c for c in json.loads((REPO / path).read_text())["cells"] if c.get("id") == cid)["source"])
    assert hashlib.sha256(src.encode()).hexdigest() == h, cid
    return src


S = {"re": re, "json": json, "Decimal": Decimal, "InvalidOperation": InvalidOperation, "NOT_ANSWERABLE": "Not answerable", "print": lambda *a, **k: None}
exec(frozen("notebooks/11_financial_evaluation.ipynb", "fin-scorer-parse", live["constants_sha256"]), S)
exec(frozen("notebooks/11_financial_evaluation.ipynb", "fin-scorer", live["source_sha256"]), S)
Q = {q["id"]: q for q in spec["questions"]}


def verdict(q, answer, status):
    if status != "ok" or answer is None:
        return "failure"
    if S["is_abstention"](answer):
        return "abstained"
    shown = json.dumps(answer) if isinstance(answer, list) else str(answer)
    if S["score_numeric"](q["answer"], shown, ambiguous="wrong") == "correct":
        return "correct"
    if any(S["score_numeric"](a, shown, ambiguous="wrong") == "correct" for a in q["period_error_values"]):
        return "period_error"
    return "wrong"


rows = [json.loads(l) for l in RUN.open()]
ing = pd.DataFrame([r for r in rows if r["event"] == "ingest"])
c = pd.DataFrame([r for r in rows if r["event"] == "cell"])
stops = [r for r in rows if r["event"] in ("stop", "done")]
c["answer"] = c.outputs.map(lambda o: o.get("answer"))
c["verdict"] = [verdict(Q[q], a, s) for q, a, s in zip(c.question, c.answer, c.status)]
c["correct"] = c.verdict.eq("correct").astype(int)
c["period_error"] = c.verdict.eq("period_error").astype(int)
note_filings = set(ing[(ing.version == "candidate") & ing.note.notna()].filing)
c["stratum"] = c.doc.map(lambda d: "C5+C6 (Five Below)" if d == "fivebelow_fy2024_ar" else "C5 only" if d in note_filings else "no change (placebo)")
out = {"run": str(RUN), "end": stops, "cells": len(c)}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; m = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return round((m - h) / d, 3), round((m + h) / d, 3)


def sign_p(f, b):
    n, k = f + b, min(f, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


rng = np.random.default_rng(14)
def paired(sub, col="correct"):
    if sub.empty:
        return None
    p = sub.pivot_table(index="question", columns="version", values=col).dropna()
    d = (p["candidate"] - p["reference"]).to_numpy()
    if d.size == 0:
        return None
    lo, hi = np.percentile([d[rng.integers(0, d.size, d.size)].mean() for _ in range(10_000)], [2.5, 97.5])
    f, b = int((d > 0).sum()), int((d < 0).sum())
    return {"n": int(d.size), "ref": round(p["reference"].mean(), 3), "cand": round(p["candidate"].mean(), 3),
            "diff": round(d.mean(), 3), "ci95": [round(lo, 3), round(hi, 3)], "fixed": f, "broken": b, "sign_p": round(sign_p(f, b), 4)}


acc = {}
for wf in ("b1", "agent"):
    acc[wf] = {}
    for risk, label in ((True, "at_risk"), (False, "controls")):
        sub = c[(c.workflow == wf) & (c.at_risk == risk)]
        r = paired(sub)
        for v in ("reference", "candidate"):
            s = sub[sub.version == v]
            r[f"{v}_wilson"] = wilson(int(s.correct.sum()), len(s))
            r[f"{v}_verdicts"] = dict(Counter(s.verdict))
        acc[wf][label] = r
    acc[wf]["all"] = paired(c[c.workflow == wf])
    acc[wf]["strata"] = {st: paired(c[(c.workflow == wf) & (c.stratum == st)]) for st in sorted(c.stratum.unique())}
    acc[wf]["strata_at_risk"] = {st: paired(c[(c.workflow == wf) & (c.stratum == st) & c.at_risk]) for st in sorted(c.stratum.unique())}
pf = sum(acc[w]["at_risk"]["fixed"] for w in acc); pb = sum(acc[w]["at_risk"]["broken"] for w in acc)
out["accuracy"] = acc
out["pooled_at_risk"] = {"fixed": pf, "broken": pb, "sign_p": round(sign_p(pf, pb), 4)}
rule = {wf: acc[wf]["at_risk"]["diff"] > 0 for wf in acc}
out["decision_rule"] = {"at_risk_improves": rule, "pooled_p_lt_0.05": sign_p(pf, pb) < 0.05,
                        "controls_lower_bound": {wf: acc[wf]["controls"]["ci95"][0] for wf in acc},
                        "controls_lb_gt_-0.10": {wf: acc[wf]["controls"]["ci95"][0] > -0.10 for wf in acc}}
out["decision_rule"]["adopt_C5"] = all(rule.values()) and out["decision_rule"]["pooled_p_lt_0.05"] and all(out["decision_rule"]["controls_lb_gt_-0.10"].values())

# Shared retrieval: B1's supplied pages per question identical across versions
b1 = c[c.workflow == "b1"].pivot_table(index="question", columns="version", values="outputs", aggfunc="first")
same = [q for q in b1.index if b1.loc[q, "reference"].get("pages_seen") == b1.loc[q, "candidate"].get("pages_seen")]
out["retrieval_identical_b1"] = {"identical": len(same), "of": len(b1), "differ": [q for q in b1.index if q not in same]}
ocr = ing.pivot_table(index="filing", columns="version", values="ocr_pages")
out["ocr_pages_by_version"] = ocr.astype(int).to_dict()

# Latency, tokens, cost
lat = []
for (wf, v), g in c.groupby(["workflow", "version"]):
    t = g.total_s.to_numpy()
    lat.append({"workflow": wf, "version": v, "n": len(g), "median_s": round(float(np.median(t)), 2), "p90_s": round(float(np.percentile(t, 90)), 2),
                "p95_s": round(float(np.percentile(t, 95)), 2), "model_median_s": round(float(g.model_s.median()), 2),
                "local_median_s": round(float(g.local_s.median()), 3), "local_p95_s": round(float(g.local_s.quantile(0.95)), 3),
                "calls_mean": round(g.model_calls.mean(), 2), "prompt_tok_mean": int(g.prompt_tokens.mean()),
                "completion_tok_mean": int(g.completion_tokens.mean()), "prompt_tok_total": int(g.prompt_tokens.sum()),
                "completion_tok_total": int(g.completion_tokens.sum()), "note_sent": int(g.note_sent.sum()),
                "charged_usd": round(g.charged_usd.sum(), 4), "status": dict(Counter(g.status)), "served": sorted({m for s in g.served for m in s})})
out["latency_tokens_cost"] = lat
# note token overhead: B1 prompt tokens, same question, candidate - reference, filings with a note
b1t = c[c.workflow == "b1"].pivot_table(index=["question", "doc"], columns="version", values="prompt_tokens").reset_index()
b1t["delta"] = b1t.candidate - b1t.reference
out["b1_prompt_token_delta_by_stratum"] = b1t.assign(st=b1t.doc.map(lambda d: "note" if d in note_filings else "no note")).groupby("st").delta.describe().round(1).to_dict()
out["ingest"] = ing[["version", "filing", "pages", "ocr_pages", "seconds"]].to_dict("records")
out["total_charged_usd"] = round(c.charged_usd.sum(), 4)
c["verdict_detail"] = c.apply(lambda r: f'{r.verdict}: {str(r.answer)[:40]}', axis=1)
changed = c.pivot_table(index=["question", "workflow"], columns="version", values="verdict_detail", aggfunc="first")
changed = changed[changed.reference.str.split(":").str[0] != changed.candidate.str.split(":").str[0]]
out["changed_verdicts"] = changed.reset_index().to_dict("records")
Path(sys.argv[2] if len(sys.argv) > 2 else "/dev/stdout").write_text(json.dumps(out, indent=1, default=str))
