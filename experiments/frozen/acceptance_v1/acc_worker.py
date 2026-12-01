"""Acceptance run of the application (written by notebook 13). PAID unless --dry. One GPU process.

    python acc_worker.py --repo REPO --spec SPEC --out OUT.jsonl --workdir DIR [--dry]

Indexes the acceptance filings (GPU, offline), warms the app, then answers every cell of the spec's seeded order with
B1App.ask / ask_agent, recording time (total, inside model calls, local), tokens, cost, failures and the outputs.
"""
import argparse
import functools
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--spec", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--workdir", required=True)
ap.add_argument("--dry", action="store_true")
args = ap.parse_args()
REPO = Path(args.repo)
sys.path.insert(0, str(REPO / "src"))
from visualdoc import agent as agent_mod, app as app_mod, citations, pipeline  # noqa: E402
from visualdoc.visual_index import ColQwen2Encoder  # noqa: E402

OUT = open(args.out, "a")


def emit(**record):
    OUT.write(json.dumps(record, default=str) + "\n")
    OUT.flush()


spec = json.loads(Path(args.spec).read_text())
code = {f: hashlib.sha256((REPO / f).read_bytes()).hexdigest() for f in spec["code"]["code_sha256"]}
if code != spec["code"]["code_sha256"]:
    raise SystemExit("the working tree is not the code recorded in the spec")
if not args.dry:
    approval = spec.get("approval") or {}
    body = {k: v for k, v in spec.items() if k != "approval"}
    if approval.get("status") != "approved" or approval.get("spec_sha256") != hashlib.sha256(
            json.dumps(body, sort_keys=True).encode()).hexdigest():
        raise SystemExit("the acceptance run needs the approval recorded in the spec")
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not exported")
emit(event="start", code=code, dry=args.dry)

# Verification time: the grounding check of both workflows (inclusive time).
verify = {"s": 0.0}


def timed_verify(fn):
    @functools.wraps(fn)
    def wrapper(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            verify["s"] += time.perf_counter() - t0
    return wrapper


pipeline.check_grounding = timed_verify(pipeline.check_grounding)
agent_mod.check_grounding = timed_verify(agent_mod.check_grounding)

calls = []
if args.dry:
    def base(**request):  # a scripted reply of the right shape: no model, no cost
        if "tools" in request:
            first = request["messages"][1]["content"]
            page = next(int(m.group(1)) for part in first if part["type"] == "text"
                        for m in [re.fullmatch(r"\[Page (\d+)\]", part["text"])] if m)
            call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(
                name="finish", arguments=json.dumps({"answer": "Not answerable", "cited_pages": [], "evidence": [],
                                                     "calculation_id": None})))
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[call]),
                                                            finish_reason="tool_calls")],
                                   model="gpt-6-luna", system_fingerprint=None, usage=None)
        reply = {"answer": "Not answerable", "cited_pages": [], "evidence": []}
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(reply)),
                                                        finish_reason="stop")],
                               model="gpt-6-luna", system_fingerprint=None, usage=None)
else:
    from openai import OpenAI
    client = OpenAI(max_retries=0, timeout=app_mod.OPENAI_TIMEOUT_S,
                    base_url=os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1")


class TimedCompletions:
    """chat.completions with timed create(); with_options() keeps the timing, so the app can cap each call's
    client timeout at the time left before its deadline (v1.1.0, C2) without losing the measurement."""

    def __init__(self, inner):
        self.inner = inner

    def with_options(self, **options):
        return TimedCompletions(self.inner.with_options(**options) if hasattr(self.inner, "with_options") else self.inner)

    def create(self, **request):
        t0 = time.perf_counter()
        try:
            response = self.inner.create(**request)
        except Exception as error:
            calls.append({"s": time.perf_counter() - t0, "ok": False, "error": f"{type(error).__name__}: {str(error)[:200]}"})
            raise
        usage = getattr(response, "usage", None)
        details = getattr(usage, "prompt_tokens_details", None)
        calls.append({"s": time.perf_counter() - t0, "ok": True, "prompt": getattr(usage, "prompt_tokens", None),
                      "completion": getattr(usage, "completion_tokens", None),
                      "cached": getattr(details, "cached_tokens", None), "model": getattr(response, "model", None),
                      "finish_reason": getattr(response.choices[0], "finish_reason", None) if response.choices else None})
        return response


completions = TimedCompletions(SimpleNamespace(create=base) if args.dry else client.chat.completions)

work = Path(args.workdir) / ("dry" if args.dry else "run")
shutil.rmtree(work, ignore_errors=True)
(work / "encoder_work").mkdir(parents=True)
shutil.copy(REPO / "data/cache/demo/encoder_work/weights_check.json", work / "encoder_work")
encoder = ColQwen2Encoder(work_dir=work / "encoder_work", device="cuda", condition="cuda-torch2.14")
ceiling = spec["budget"]["ceiling_charged_usd"]
app = app_mod.B1App(data_dir=work / "app", live=True, create=completions.create, encoder=encoder,
                    session_ceiling_usd=ceiling, per_request_ceiling_usd=0.03)

# Ingestion (offline): open, page text, visual index on the GPU.
docs = {}
for name in spec["filings"]:
    t0 = time.perf_counter()
    document = app.open_document(REPO / "data/external/independent_filings/pdfs" / f"{name}.pdf")
    t1 = time.perf_counter()
    app.page_texts(document)
    t2 = time.perf_counter()
    if not app.has_visual_index(document):
        app.build_visual_index(document)
    t3 = time.perf_counter()
    docs[name] = document
    emit(event="ingest", filing=name, pages=document.page_count, ocr_pages=len(document.ocr_pages),
         open_s=round(t1 - t0, 3), page_text_s=round(t2 - t1, 3), index_s=round(t3 - t2, 3))
for document in docs.values():  # warm: index in memory, query model loaded
    app.visual_retriever(document).rank("warm-up question for the acceptance run")

questions = {q["id"]: q for q in spec["questions"]}
failures = 0
for n, cell in enumerate(spec["execution_order"], 1):
    q = questions[cell["question"]]
    worst = spec["budget"]["cell_worst_case_usd"][cell["workflow"]]
    if app.spent_usd + worst > ceiling:
        emit(event="stop", reason="ceiling", cells_done=n - 1, spent_charged_usd=app.spent_usd)
        break
    calls.clear()
    verify["s"] = 0.0
    before = app.spent_usd
    t0 = time.perf_counter()
    status, error, out = "ok", None, {}
    try:
        if cell["workflow"] == "b1":
            answer = app.ask(docs[q["doc"]], q["question"])
            r = answer.result
            out = {"answer": r.reply.answer, "cited": r.reply.cited_pages, "pages_seen": r.supplied_pages,
                   "evidence": [{"page": e.page, "quote": e.quote} for e in r.reply.evidence],
                   "parse_error": r.reply.error, "citations_ok": r.citations.ok,
                   "quotes_supported": r.grounding.quotes_supported, "long_quotes": list(r.grounding.long_quotes),
                   "numeric_support": r.grounding.numeric_support, "retriever": r.retriever,
                   "fallback_reason": r.fallback_reason}
            if r.reply.error:
                status, error = "schema_error", r.reply.error
        else:
            answer = app.ask_agent(docs[q["doc"]], q["question"])
            r = answer.result
            out = {"answer": r.answer, "cited": r.cited_pages, "pages_seen": r.pages_seen, "evidence": r.evidence,
                   "error": r.error, "aborted": r.aborted, "actions": [s.action for s in r.steps],
                   "forced_finish": r.forced_finish, "citations_ok": r.citations.get("ok"),
                   "quotes_supported": r.grounding.get("quotes_supported"), "long_quotes": r.grounding.get("long_quotes"),
                   "calculations": {k: v["status"] for k, v in r.calculations.items()},
                   "calculation_used": r.calculation_id, "retriever": r.retriever,
                   "fallback_used": answer.b1_fallback is not None, "warnings": r.warnings}
            if answer.b1_fallback is not None:
                out["answer"] = answer.b1_fallback.result.reply.answer
                out["cited"] = answer.b1_fallback.result.reply.cited_pages
            if r.aborted:
                status, error = ("deadline" if r.aborted.startswith("deadline") else
                                 "aborted"), r.aborted
            elif r.error:
                status, error = "invalid_finish", r.error
    except Exception as exc:  # recorded; the run continues unless API failures repeat
        status, error = "error", f"{type(exc).__name__}: {str(exc)[:300]}"
    total = time.perf_counter() - t0
    model_s = sum(c["s"] for c in calls)
    failures = failures + 1 if any(not c["ok"] for c in calls) else 0
    emit(event="cell", n=n, question=q["id"], doc=q["doc"], qtype=q["type"], workflow=cell["workflow"], status=status,
         error=error, total_s=round(total, 4), model_s=round(model_s, 4), local_s=round(total - model_s, 4),
         verify_s=round(verify["s"], 4), model_calls=len(calls), call_s=[round(c["s"], 3) for c in calls],
         prompt_tokens=sum(c.get("prompt") or 0 for c in calls), completion_tokens=sum(c.get("completion") or 0 for c in calls),
         cached_prompt_tokens=sum(c.get("cached") or 0 for c in calls),
         truncated_calls=sum(1 for c in calls if c.get("finish_reason") == "length"),
         served=sorted({str(c.get("model")) for c in calls if c.get("ok")}),
         charged_usd=round(app.spent_usd - before, 9), spent_charged_usd=app.spent_usd, outputs=out)
    if failures >= 3:
        emit(event="stop", reason="3 consecutive API failures", cells_done=n)
        break
emit(event="done", spent_charged_usd=app.spent_usd)
