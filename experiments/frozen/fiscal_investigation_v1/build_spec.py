"""Write experiments/specs/fiscal_dev_v1.json (approval pending) from the verified questions."""
import hashlib, json, random, re, sys
from decimal import Decimal as D, ROUND_HALF_UP
REPO = "/home/onyxia/work/Multimodal-Document-Intelligence"
Q = json.load(open(sys.argv[1]))
NUM = re.compile(r"\(?\d[\d,]*(?:\.\d+)?\)?")


def value(text):
    neg = text.startswith("(") and text.endswith(")")
    v = D(text.strip("()").replace(",", ""))
    return -v if neg else v


def row_values(v):
    return [value(n) for n in NUM.findall(v["printed_row"][len(v["row"]):]) if n.strip("()")]


def fmt(x, places):
    return str(x.quantize(D(1).scaleb(-places), rounding=ROUND_HALF_UP))


for q in Q:  # values an answer from another period's column would give
    alts = []
    if q["type"] != "computation":
        v = q["verify"][0]
        if "printed_row" in v:
            alts = [n for j, n in enumerate(NUM.findall(v["printed_row"][len(v["row"]):])) if n.strip("()") and j != v["column"]]
    else:
        v0, v1 = q["verify"]
        a, b = row_values(v0), row_values(v1)
        shift = 1 if v0["row"] == v1["row"] else 0  # growth over the next older pair, or a ratio one period earlier
        c0, c1 = v0["column"] + 1, v1["column"] + 1
        if c0 < len(a) and c1 < len(b):
            x, y = a[c0], b[c1]
            if q["answer"].endswith("%"):
                alts.append(fmt((x / y - 1) * 100, 1) + "%")
            elif "." in q["answer"]:
                alts.append(fmt(x / y, 2))
            else:
                alts.append(str(x - y))
    if q["id"] == "fivebelow-3":  # unlabelled total row: the other column read from the page image (February 3, 2024)
        alts = ["3,872,037"]
    q["period_error_values"] = alts
spec_q = [{k: q[k] for k in ("id", "doc", "type", "at_risk", "question", "answer", "evidence_pages", "period_error_values")}
          | {"verified": [{kk: vv for kk, vv in v.items() if kk in ("page", "row", "column", "printed", "visual")} for v in q["verify"]]}
          for q in Q]
rng = random.Random(20261202)
blocks = [q["id"] for q in spec_q]
rng.shuffle(blocks)
order = []
for qid in blocks:
    cells = [{"question": qid, "version": v, "workflow": w} for v in ("reference", "candidate") for w in ("b1", "agent")]
    rng.shuffle(cells)
    order += cells
v110 = json.load(open(f"{REPO}/experiments/specs/app_v1.1.0.json"))["code_sha256"]
cand = {f: hashlib.sha256(open(f"{REPO}/{f}", "rb").read()).hexdigest() for f in v110}
man = json.load(open(f"{REPO}/data/external/fiscal_dev/manifest.json"))["files"]
spec = {
    "experiment": "fiscal_dev_v1", "status": "draft", "date_drafted": "2026-12-02",
    "purpose": "Controlled development evaluation of fiscal-period interpretation: v1.1.0 (release) vs the v1.3.0 candidate "
               "(C5 the filing's own fiscal-year definitions given to the reader; C6 OCR for unreadable text layers).",
    "root_cause": {
        "finding": "Fiscal-period errors come from table interpretation, not extraction or retrieval of the table: the page "
                   "images are legible, but the question names a fiscal year in the company's convention while the column "
                   "headers show period-end dates or their years (Torrid: fiscal 2024 = column dated 2025), and companies "
                   "differ (Macy's, Gap, Kohl's, Torrid, Five Below name by start year; Signet, Boot Barn by end year). The "
                   "definition is printed on another page (cover, MD&A or notes) that retrieval reached the reader's top 4 "
                   "pages for only 4 of 6 filings tested. The calculator inherits the error: an operand's period is stated "
                   "by the model and cannot be verified.",
        "secondary": "Unreadable text layers (Five Below: 79/80 pages) silently disable every text-based step (search "
                     "fallback, text tool, quote verification, calculator provenance); the page images remain readable.",
        "evidence": "notebook 14 (offline investigation) and docs/performance.md section 9"},
    "conditions": {"C5": "documents.fiscal_period_definitions / fiscal_period_note: verbatim defining sentences (up to 3, "
                         "with pages) added after the question in the B1 request and the agent's first message; none found "
                         "= request unchanged",
                   "C6": "documents.text_layer_garbled: a page with > 5 % rare characters is read by OCR"},
    "versions": {"reference": {"name": "v1.1.0", "tag": "v1.1.0", "code_sha256": v110, "loaded_as": "visualdoc_ref"},
                 "candidate": {"name": "v1.3.0 candidate", "branch": "fix/fiscal-periods", "code_sha256": cand}},
    "reference_package_root": f"{REPO}/.ref_v1.1.0",
    "filings": {n: {k: man[n][k] for k in ("url", "sha256", "pages", "fiscal_naming")} for n in sorted({q["doc"] for q in spec_q})},
    "questions": spec_q, "questions_sha256": hashlib.sha256(json.dumps(spec_q, sort_keys=True).encode()).hexdigest(),
    "gold_verification": "every gold is the printed value in the verified row and column of its page (text layer, or OCR "
                         "for Five Below; fivebelow-3 checked on the page image); the column-to-period mapping follows "
                         "the filing's own definition. No benchmark label is used.",
    "execution_order": order, "order_seed": 20261202,
    "conditions_of_run": "one GPU process; both versions share one encoder (identical retrieval); separate reply caches; "
                         "every answer uncached; documents opened, indexed and warmed before the first cell",
    "scoring": {"rule": "S-F score_numeric (notebook 11 cells fin-scorer-parse / fin-scorer, hash-checked as in perf_live_v1) "
                        "at the reference's displayed precision; abstentions, errors and several-number replies are not correct",
                "period_error": "the reply's single number equals one of the question's period_error_values (the same "
                                "row's other-period values, or the computation shifted one period)"},
    "analysis": {
        "primary": "accuracy on the 15 at-risk questions, candidate vs reference, per workflow and pooled; exact two-sided "
                   "sign test on discordant pairs; period-error counts",
        "secondary": ["accuracy on the 51 controls (paired difference, bootstrap 95 % CI): harm check",
                      "overall accuracy by filing and question type",
                      "latency end to end / model / local (median, p90, p95 measured directly), prompt tokens (note size)",
                      "charged and observed cost; failures; C6 effect on Five Below; ingestion time with OCR"],
        "decision_rule": "adopt C5 if at-risk accuracy improves in both workflows with a pooled sign-test p < 0.05 and the "
                         "control difference's 95 % lower bound is above -0.10; otherwise do not adopt and report. C6 is "
                         "judged on Five Below (extraction recovered, no regression) and on its offline calibration.",
        "limits": "15 at-risk questions: only a large effect is detectable; one replicate; the reader varies run to run "
                  "(perf_live_v1: 84 % identical B1 answers on identical requests); questions written by Claude"},
    "budget": {"ceiling_charged_usd": 1.50, "cell_worst_case_usd": {"b1": 0.001, "agent": 0.03},
               "expected_charged_usd": 1.02, "expected_observed_usd": 0.40,
               "basis": "acceptance_v1 per-question charges (B1 $0.0008, agent $0.0069) x 66 questions x 2 versions"},
    "stop_rules": ["refuse a cell whose worst case could cross the ceiling (the run stops)", "3 consecutive API failures",
                   "no rerun because of results"],
    "approval": {"status": "pending"}}
open(f"{REPO}/experiments/specs/fiscal_dev_v1.json", "w").write(json.dumps(spec, indent=1) + "\n")
print("questions", len(spec_q), "at risk", sum(q["at_risk"] for q in spec_q), "cells", len(order),
      "| period-error values missing for", [q["id"] for q in spec_q if not q["period_error_values"] and q["at_risk"]])
