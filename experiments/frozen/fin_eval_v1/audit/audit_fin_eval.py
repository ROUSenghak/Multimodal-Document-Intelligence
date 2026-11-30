"""Independent audit of the frozen fin_eval_v1 full run.

Reads only the frozen package and the committed spec/code, never the API. It does not
reuse notebook 11's scoring functions: it checks the run's integrity (counts, order,
models, money, limits, code identity) and that the evaluation tables are consistent
with the per-episode table.

    python experiments/frozen/fin_eval_v1/audit/audit_fin_eval.py   # from the repo root
Writes experiments/frozen/fin_eval_v1/AUDIT.json.
"""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PKG = ROOT / "experiments/frozen/fin_eval_v1"
FULL = PKG / "full_20261130T134107Z_6559626c"
SPEC = ROOT / "experiments/specs/fin_eval_v1.json"

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "ok": bool(ok), "detail": str(detail)})


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


spec = json.loads(SPEC.read_text())
settings = json.loads((FULL / "settings.json").read_text())
recs = [json.loads(line) for line in (FULL / "items.jsonl").open()]
calls = [json.loads(line) for line in (FULL / "calls.jsonl").open()]
totals = json.loads((FULL / "eval/totals.json").read_text())
episodes = list(csv.DictReader((FULL / "eval/episodes.csv").open()))
summary = list(csv.DictReader((FULL / "eval/summary_by_arm.csv").open()))
contrasts = list(csv.DictReader((FULL / "eval/paired_contrasts.csv").open()))

# --- protocol identity
spec_sha = sha(SPEC)
check("spec sha256 in settings equals the committed spec", settings["spec_sha256"] == spec_sha, spec_sha)
check("totals.json names the same spec", totals["spec_sha256"] == spec_sha)
bad = {p: h for p, h in spec["code_sha256"].items() if sha(ROOT / p) != h}
check("every measured module matches the spec's code fingerprint", not bad, bad or f"{len(spec['code_sha256'])} files")
check("settings mode is full", settings["mode"] == "full")

# --- population and order
blocks = settings["blocks"]
check("408 blocks", len(blocks) == 408, len(blocks))
ds = Counter(b["dataset"] for b in blocks)
check("108 FinanceBench + 300 TAT-DQA blocks", ds == Counter(financebench=108, tatdqa=300), dict(ds))
check("each block lists the 3 arms once", all(sorted(b["arms"]) == ["AGa", "AGb", "B1"] for b in blocks))
check("1224 episode records", len(recs) == 1224, len(recs))
planned = [(b["block"], b["dataset"], b["item"], arm) for b in blocks for arm in b["arms"]]
executed = [(r["block"], r["dataset"], r["item"], r["arm"]) for r in recs]
check("episodes executed exactly in the seeded block and arm order", planned == executed)
check("no item repeated across blocks", len({(b["dataset"], b["item"]) for b in blocks}) == 408)

# --- execution
check("every episode status ok", all(r["status"] == "ok" for r in recs), Counter(r["status"] for r in recs))
check("every episode live (no offline placeholder)",
      all(r["result"]["mode"] == "live" and not r["result"].get("offline_placeholder") for r in recs))
b1 = {r["block"]: r for r in recs if r["arm"] == "B1"}
agents = [r for r in recs if r["arm"] != "B1"]
check("no B1 reply-cache hit (all fresh requests)", not any(r["result"]["result"].get("cache_hit") for r in b1.values()))
warm_ok = sum(r["result"]["result"]["warm_pages"] == b1[r["block"]]["result"]["result"]["retrieved_pages"] for r in agents)
check("each agent episode starts from B1's retrieved pages of the same block", warm_ok == len(agents), f"{warm_ok}/{len(agents)}")
ncalls = [r["result"]["result"]["calls"] for r in agents]
check("agent calls per episode <= 8", max(ncalls) <= 8, f"max {max(ncalls)}")
cap = spec["budget"]["per_question_upper_usd"]["AG"]
ep_max = max(r["result"]["charged_usd"] for r in agents)
check("agent charged per episode <= $0.03 cap", ep_max <= cap + 1e-9, f"max {ep_max:.6f}")

# --- calls, models, money
kinds = Counter(c["record"] for c in calls)
check("calls log: attempts = agent calls + B1 answers",
      kinds["attempt"] == kinds["agent_call"] + kinds["answer"], dict(kinds))
check("api_calls in totals equals attempts", totals["api_calls"] == kinds["attempt"], kinds["attempt"])
served = Counter(c.get("served_model") for c in calls if c["record"] == "agent_call")
served.update((c.get("reply") or {}).get("served_model") for c in calls if c["record"] == "answer")
check("every call served by gpt-6-luna", set(served) == {"gpt-6-luna"}, dict(served))
check("every agent call status ok", all(c.get("status") == "ok" for c in calls if c["record"] == "agent_call"))
charged = round(sum(float(c["charged_usd"]) for c in calls if c["record"] == "attempt"), 6)
observed = round(sum(float(c.get("observed_usd") or 0) for c in calls if c["record"] in ("agent_call", "answer")), 6)
check("charged sum equals totals.json", math.isclose(charged, totals["charged_usd"], abs_tol=1e-6), charged)
check("observed sum equals totals.json", math.isclose(observed, totals["observed_usd"], abs_tol=1e-6), observed)
check("charged sum equals the episodes' charged sum",
      math.isclose(charged, sum(r["result"]["charged_usd"] for r in recs), abs_tol=1e-6))
last = max(float(c["session_spent_usd"]) for c in calls if c["record"] == "attempt")
check("session spend under the $8.00 ceiling", last <= spec["budget"]["ceiling_usd"], f"{last:.6f}")

# --- evaluation tables consistent with the per-episode table
check("episodes.csv has 1224 rows", len(episodes) == 1224)
by = defaultdict(Counter)
for e in episodes:
    by[(e["dataset"], e["arm"])][e["score"]] += 1
mism = []
for s in summary:
    c = by[(s["dataset"], s["arm"])]
    for col, key in (("correct", "correct"), ("wrong", "wrong"), ("abstained", "abstained")):
        if int(float(s[col])) != c[key]:
            mism.append((s["dataset"], s["arm"], col, s[col], c[key]))
check("summary counts equal the episode table", not mism, mism or dict((f"{k[0]}/{k[1]}", dict(v)) for k, v in by.items()))

# TAT-DQA paired contrast recomputed from the episode table (no labels needed there)
tat = defaultdict(dict)
for e in episodes:
    if e["dataset"] == "tatdqa":
        tat[e["item"]][e["arm"]] = 1.0 if e["score"] == "correct" else 0.0
d_ag = sum((v["AGa"] + v["AGb"]) / 2 - v["B1"] for v in tat.values()) / len(tat)
row = next(c for c in contrasts if c["dataset"] == "tatdqa" and c["contrast"] == "AG - B1")
check("TAT-DQA AG - B1 recomputed", math.isclose(d_ag, float(row["delta"]), abs_tol=1e-9), f"{d_ag:.4f}")
agree = sum(v["AGa"] == v["AGb"] for v in tat.values()) / len(tat)
row = next(c for c in contrasts if c["dataset"] == "tatdqa" and c["contrast"].startswith("AGa = AGb"))
check("TAT-DQA replicate agreement recomputed", math.isclose(agree, float(row["delta"]), abs_tol=1e-9), f"{agree:.4f}")

# owner queue: blind (no arm column) and covers every FinanceBench episode awaiting a label
queue = list(csv.DictReader((FULL / "owner_queue_unlabelled.csv").open()))
check("owner queue has no arm column", "arm" not in queue[0])
check("owner queue unlabelled", all(not q["label"] for q in queue), len(queue))
awaiting = sum(e["score"] == "pending" for e in episodes)
check("owner queue size consistent with episodes awaiting a label (queue <= episodes)",
      0 < len(queue) <= awaiting, f"queue {len(queue)}, episodes awaiting {awaiting}")

out = {"package": str(PKG.relative_to(ROOT)), "passed": sum(c["ok"] for c in checks), "total": len(checks), "checks": checks}
(PKG / "AUDIT.json").write_text(json.dumps(out, indent=1) + "\n")
print(f"{out['passed']}/{out['total']} checks passed")
for c in checks:
    if not c["ok"]:
        print("FAIL", c["check"], c["detail"])
