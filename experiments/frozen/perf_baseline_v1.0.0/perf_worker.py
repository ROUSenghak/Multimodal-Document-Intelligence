"""VisualDoc performance worker (written by notebook 12; run in a fresh process per measurement).

    python perf_worker.py MODE --src SRC_PARENT --out OUT.jsonl [options]

MODE: ingest | qa | quote | lock | lifecycle.  SRC_PARENT holds the ``visualdoc`` package under test (the
working tree's ``src`` or the extracted v1.0.0 reference). Offline: the model is a zero-latency scripted
stand-in, so every time measured here is local processing. No network, no paid call.
"""
import argparse
import functools
import hashlib
import json
import os
import random
import re
import shutil
import sys
import threading
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

T_PROCESS = time.perf_counter()
ap = argparse.ArgumentParser()
ap.add_argument("mode")
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--workdir", required=True)
ap.add_argument("--repo", required=True)
ap.add_argument("--inputs", required=True)  # the synthetic document and the TAT-DQA dev list (notebook 12)
ap.add_argument("--device", default="cuda")
ap.add_argument("--pdf", action="append", default=[])
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--seed", type=int, default=20261201)
ap.add_argument("--cycles", type=int, default=2)
ap.add_argument("--no-spans", action="store_true")  # instrumentation-overhead check: nothing is wrapped
ap.add_argument("--limit", type=int, default=0)  # smoke tests only: first N workload items per kind
args = ap.parse_args()
sys.path.insert(0, args.src)
REPO = Path(args.repo)
WORK = Path(args.workdir)
INPUTS = Path(args.inputs)
OUT = open(args.out, "a")

import psutil  # noqa: E402

PROC = psutil.Process()
t = time.perf_counter()
from visualdoc import agent as agent_mod, app as app_mod, calculator, citations, documents, pipeline, retrieval, visual_index  # noqa: E402
IMPORT_S = time.perf_counter() - t
assert Path(app_mod.__file__).resolve().is_relative_to(Path(args.src).resolve()), app_mod.__file__
CODE = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(app_mod.__file__).parent.glob("*.py"))}


def vram():
    if args.device != "cuda":
        return {}
    import torch
    if not torch.cuda.is_available():
        return {}
    free, total = torch.cuda.mem_get_info()
    return {"vram_alloc_mb": round(torch.cuda.memory_allocated() / 1e6, 1),
            "vram_peak_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
            "vram_free_mb": round(free / 1e6, 1)}


def emit(**record):
    record.update(mode=args.mode, rss_mb=round(PROC.memory_info().rss / 1e6, 1), **vram())
    OUT.write(json.dumps(record, default=str) + "\n")
    OUT.flush()


# --- instrumentation: inclusive and exclusive time of wrapped functions ----------------------------------
class Spans:
    def __init__(self):
        self.local = threading.local()
        self.records = []

    def stack(self):
        if not hasattr(self.local, "s"):
            self.local.s = []
        return self.local.s

    def wrap(self, label, fn):
        @functools.wraps(fn)
        def wrapper(*a, **k):
            frame = [0.0, time.perf_counter()]
            self.stack().append(frame)
            try:
                return fn(*a, **k)
            finally:
                dt = time.perf_counter() - frame[1]
                self.stack().pop()
                self.records.append((label, dt, dt - frame[0]))
                if self.stack():
                    self.stack()[-1][0] += dt
        return wrapper

    def patch(self, owner, attr, label):
        if args.no_spans or not hasattr(owner, attr):
            return
        original = owner.__dict__[attr] if isinstance(owner, type) else getattr(owner, attr)
        if isinstance(original, staticmethod):
            setattr(owner, attr, staticmethod(self.wrap(label, original.__func__)))
        else:
            setattr(owner, attr, self.wrap(label, original))

    def take(self, start):
        return [(n, round(i, 6), round(e, 6)) for n, i, e in self.records[start:]]


S = Spans()
for name in ("extract_pages", "render_pages", "select_profiled_pages_within_context", "build_profiled_request",
             "check_profiled_request", "profiled_request_fingerprint", "check_citations", "check_grounding"):
    S.patch(pipeline, name, f"pipeline.{name}")
S.patch(citations, "quote_match_score", "verify.quote_match_score")
S.patch(calculator, "quote_match_score", "calc.quote_match_score")
S.patch(calculator, "_best_window", "calc._best_window")
for name in ("prompt_token_bound", "calculate", "check_citations", "check_grounding", "page_text_result"):
    S.patch(agent_mod, name, f"agent.{name}")
for name in ("search_pages", "read_pages", "extract_text", "zoom_region", "calculate", "validate_finish"):
    S.patch(agent_mod._Episode, name, f"tool.{name}")
S.patch(app_mod, "run_agent", "agent.run_agent")
S.patch(app_mod, "zoom_region", "tool.zoom_render")
S.patch(app_mod, "inspect_document", "doc.inspect_document")
S.patch(app_mod, "extract_pages", "doc.extract_pages")
S.patch(retrieval.BM25Index, "__init__", "bm25.build")
S.patch(retrieval.BM25Index, "rank", "bm25.rank")
S.patch(retrieval.CachedVisualIndex, "rank", "visual.rank")
S.patch(visual_index.StoreQueryEncoder, "__call__", "query.lookup")
S.patch(visual_index.ColQwen2Encoder, "encode_query", "query.encode")
S.patch(visual_index.ColQwen2Encoder, "_model", "encoder.load_model")
S.patch(visual_index.ColQwen2Encoder, "encode_pages", "encoder.encode_pages")
S.patch(visual_index.VisualIndexStore, "load", "store.load_index")
S.patch(visual_index.VisualIndexStore, "stored_encoder", "store.stored_encoder")
for name in ("visual_retriever", "page_texts", "page_png", "_log", "open_document", "build_visual_index"):
    S.patch(app_mod.B1App, name, f"app.{name}")
S.patch(app_mod.AppReplyCache, "put", "cache.put")
S.patch(pipeline.MemoryReplyCache, "get", "cache.get")


# --- scripted zero-latency model --------------------------------------------------------------------------
def usage(prompt):
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=60,
                           prompt_tokens_details=SimpleNamespace(cached_tokens=0))


def typo(text):
    """One character changed in the first word of 4+ letters: a near-verbatim quote, as readers produce."""
    m = re.search(r"[A-Za-z]{4,}", text)
    if not m:
        return text
    i = m.start() + 1
    return text[:i] + ("x" if text[i] != "x" else "y") + text[i + 1:]


class B1Model:
    """Cites the first supplied page. Even items: a verbatim 12-word quote; odd: a 25-word quote with one typo."""

    def __init__(self, texts, item):
        self.texts, self.item = texts, item

    def __call__(self, **request):
        start = time.perf_counter()
        tags = [int(m.group(1)) for part in request["messages"][1]["content"] if part["type"] == "text"
                for m in [re.fullmatch(r"\[Page (\d+)\]", part["text"])] if m]
        words = self.texts().get(tags[0], "").split()
        quote = " ".join(words[:12]) if self.item % 2 == 0 else typo(" ".join(words[:25]))
        payload = {"answer": "PLACEHOLDER", "cited_pages": tags[:1],
                   "evidence": [{"page": tags[0], "quote": quote}] if quote else []}
        S.records.append(("model.scripted", time.perf_counter() - start, time.perf_counter() - start))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)),
                                                        finish_reason="stop")],
                               model="gpt-6-luna", system_fingerprint=None, usage=usage(4000))


NUM = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w])")


def operand_lines(text):
    out = []
    for line in text.splitlines():
        words = line.split()
        if 3 <= len(words) <= 20 and any(c.isalpha() for c in line):
            nums = NUM.findall(line)
            if nums:
                out.append((" ".join(words), nums[0]))
    return out


class AgentModel:
    """search -> read 4 new pages -> extract_text(warm[0]) -> calculate(a / b) -> finish (5 calls).

    Odd items quote operand a with one typo in a word (near-verbatim, exercising the fuzzy matcher)."""

    def __init__(self, question, texts, item):
        self.question, self.texts, self.item, self.n, self.calc = question, texts, item, 0, None

    def tool(self, name, arguments):
        call = SimpleNamespace(id=f"call_{self.n}", type="function",
                               function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[call]),
                                                        finish_reason="tool_calls")],
                               model="gpt-6-luna", system_fingerprint=None, usage=usage(5000 + 1500 * self.n))

    def __call__(self, **request):
        start = time.perf_counter()
        try:
            return self.step(request)
        finally:
            S.records.append(("model.scripted", time.perf_counter() - start, time.perf_counter() - start))

    def step(self, request):
        self.n += 1
        msgs = request["messages"]
        warm = [int(m.group(1)) for part in msgs[1]["content"] if part["type"] == "text"
                for m in [re.fullmatch(r"\[Page (\d+)\]", part["text"])] if m]
        forced = request["tool_choice"] != "required"
        last_tool = next((m["content"] for m in reversed(msgs) if m["role"] == "tool"), "")
        if not forced and self.n == 1:
            return self.tool("search_pages", {"query": " ".join(self.question.split()[:8])})
        if not forced and self.n == 2:
            found = [int(p) for p, seen in re.findall(r"p\.(\d+) \([0-9.]+(, seen)?\)", last_tool) if not seen]
            return self.tool("read_pages", {"pages": found[:4] or warm[:1]})
        if not forced and self.n == 3:
            return self.tool("extract_text", {"page": warm[0]})
        seen = sorted({int(p) for p in re.findall(r"\[Page (\d+)\]", json.dumps(msgs))})
        texts = self.texts()
        if not forced and self.n == 4:
            pairs = [(p, q, v) for p in seen for q, v in operand_lines(texts.get(p, ""))]
            if len(pairs) >= 2:
                (pa, qa, va), (pb, qb, vb) = pairs[0], pairs[1]
                if self.item % 2 == 1:
                    qa = typo(qa)
                self.calc = (Decimal(va.replace(",", "")) / Decimal(vb.replace(",", "")), pa, pb, qa, qb)
                ops = [{"id": "a", "label": "a", "value": va, "unit": "USD", "scale": "millions", "period": "FY2017",
                        "page": pa, "quote": qa},
                       {"id": "b", "label": "b", "value": vb, "unit": "USD", "scale": "millions", "period": "FY2017",
                        "page": pb, "quote": qb}]
                return self.tool("calculate", {"operands": ops, "expression": "a / b", "metric": None,
                                               "output_scale": None, "decimals": None})
        if self.calc is not None and "REFUSED" not in last_tool:
            ratio, pa, pb, qa, qb = self.calc
            ev = [{"page": pa, "quote": qa}] + ([{"page": pb, "quote": qb}] if pb != pa else [])
            return self.tool("finish", {"answer": f"{ratio:.3f}", "cited_pages": sorted({pa, pb}), "evidence": ev,
                                        "calculation_id": "c1"})
        page = warm[0]
        quote = " ".join(texts.get(page, "").split()[:12])
        return self.tool("finish", {"answer": "PLACEHOLDER", "cited_pages": [page] if quote else [],
                                    "evidence": [{"page": page, "quote": quote}] if quote else [],
                                    "calculation_id": None})


ROUTER = {"create": None}


def new_app(data_dir, encoder=None):
    return app_mod.B1App(data_dir=data_dir, live=True, create=lambda **r: ROUTER["create"](**r), encoder=encoder,
                         session_ceiling_usd=1e6, per_request_ceiling_usd=0.05)


def gpu_encoder(data_dir):
    cond = "cuda-torch2.14" if args.device == "cuda" else "e5"
    (data_dir / "encoder_work").mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "data/cache/demo/encoder_work/weights_check.json", data_dir / "encoder_work")
    return visual_index.ColQwen2Encoder(model_dir=REPO / "data/cache/hf/colqwen2-v1.0-hf@ddc07d2317c8",
                                        work_dir=data_dir / "encoder_work", device=args.device, condition=cond)


def b1_outputs(answer):
    r = answer.result
    return {"fingerprint": r.request_fingerprint, "retriever": r.retriever, "supplied": r.supplied_pages,
            "quote_scores": [list(x) for x in r.grounding.quote_scores], "numeric_support": r.grounding.numeric_support,
            "citations_ok": r.citations.ok, "cache_hit": r.cache_hit}


def agent_outputs(answer):
    r = answer.result
    return {"actions": [s.action for s in r.steps], "answer": r.answer, "cited": r.cited_pages, "error": r.error,
            "calculations": {k: {"status": v["status"], "result": v["result"], "reasons": v["reasons"],
                                 "checks": [[c["name"], c["ok"], c["detail"]] for c in v["checks"]]}
                             for k, v in r.calculations.items()},
            "quote_scores": [list(x) for x in r.grounding["quote_scores"]], "pages_seen": r.pages_seen}


def ask(app, doc, question, workflow, item):
    ROUTER["create"] = (B1Model(lambda: app.page_texts(doc), item) if workflow == "b1"
                        else AgentModel(question, lambda: app.page_texts(doc), item))
    start = len(S.records)
    t0 = time.perf_counter()
    answer = app.ask(doc, question) if workflow == "b1" else app.ask_agent(doc, question)
    total = time.perf_counter() - t0
    spans = S.take(start)
    model = sum(e for n, i, e in spans if n == "model.scripted")
    return answer, {"total_s": round(total, 6), "local_s": round(total - model, 6), "spans": spans,
                    "query_encoded": any(n == "query.encode" for n, _, _ in spans)}


# --- workload (development data only) ----------------------------------------------------------------------
def workload():
    import pandas as pd
    mmlb = REPO / "data/external/mmlongbench_doc/documents"
    docs = {"AMAZON_2017_10K.pdf": mmlb / "AMAZON_2017_10K.pdf", "COSTCO_2021_10K.pdf": mmlb / "COSTCO_2021_10K.pdf"}
    qs = pd.read_parquet(REPO / "data/processed/mmlongbench_doc/questions.parquet")
    tenk = [(docs[r.doc_id], " ".join(str(r.question).split())) for r in qs.itertuples() if r.doc_id in docs]
    synth = INPUTS / "SYNTH_AMAZON+COSTCO_161p.pdf"
    tat_list = (INPUTS / "tat_dev_profile_docs.txt").read_text().split()
    tat_dev = {d["doc"]["uid"]: d for d in json.load(open(REPO / "data/external/tatdqa/tatdqa_dataset_dev.json"))}
    tat = [(Path(p), sorted(tat_dev[Path(p).stem]["questions"], key=lambda q: q["order"])[0]["question"])
           for p in tat_list]
    items = {"10k": [(p, q) for p, q in tenk], "synthetic_161p": [(synth, q) for _, q in tenk], "tat_dev": tat}
    n = args.limit or None
    return [(p, q, kind) for kind, rows in items.items() for p, q in rows[:n]]


def prepare_store(data_dir):
    """Copy the development 10-K indexes (condition cuda-torch2.14) and build the synthetic one from them."""
    store = visual_index.VisualIndexStore(data_dir / "visual_index")
    src = visual_index.VisualIndexStore(REPO / "data/cache/fin_eval/visual_index")
    mmlb = REPO / "data/external/mmlongbench_doc/documents"
    keys = []
    for name in ("AMAZON_2017_10K.pdf", "COSTCO_2021_10K.pdf"):
        key = visual_index.IndexKey(documents.sha256_file(mmlb / name))
        store.path(key).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src.path(key), store.path(key))
        keys.append(key)
    a, c = store.load(keys[0]), store.load(keys[1])
    pages = {**a, **{len(a) + p: v for p, v in c.items()}}
    synth = INPUTS / "SYNTH_AMAZON+COSTCO_161p.pdf"
    pngs = documents.render_pages(synth, list(range(1, len(pages) + 1)))
    enc = dict(store.stored_encoder(keys[0]), synthetic="AMAZON_2017_10K + COSTCO_2021_10K (profiling only)")
    store.save(visual_index.IndexKey(documents.sha256_file(synth)), pages,
               png_sha256={p: hashlib.sha256(b).hexdigest() for p, b in pngs.items()}, encoder=enc)
    built = WORK / "index_data" / "visual_index"  # TAT-DQA indexes built by mode "index" (a separate process)
    for path in built.rglob("*.safetensors"):
        target = data_dir / "visual_index" / path.relative_to(built)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, target)


# --- modes -------------------------------------------------------------------------------------------------
def mode_ingest():
    """Fresh process per document: open (validate, hash, profile), page text, render all, BM25."""
    import tempfile
    for pdf in args.pdf:
        with tempfile.TemporaryDirectory() as tmp:
            app = app_mod.B1App(data_dir=tmp)
            start = len(S.records)
            t0 = time.perf_counter()
            doc = app.open_document(pdf)
            open_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            texts = app.page_texts(doc)
            text_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            pngs = documents.render_pages(doc.path, list(range(1, doc.page_count + 1)))
            render_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            retrieval.BM25Index(texts)
            bm25_s = time.perf_counter() - t0
            emit(event="ingest", pdf=Path(pdf).name, pages=doc.page_count, ocr_pages=len(doc.ocr_pages),
                 open_s=round(open_s, 4), first_page_texts_s=round(text_s, 4), render_all_s=round(render_s, 4),
                 bm25_s=round(bm25_s, 4), png_mean_bytes=round(sum(map(len, pngs.values())) / len(pngs)),
                 spans=S.take(start), peak_rss_mb=round(PROC.memory_info().rss / 1e6, 1))


def mode_index():
    """Ingestion with the GPU encoder in a fresh process: open, then build each document's visual index."""
    data = WORK / "index_data"
    shutil.rmtree(data, ignore_errors=True)
    data.mkdir(parents=True)
    app = new_app(data, gpu_encoder(data))
    pdfs = [Path(p) for p in args.pdf] or [p for p, _, kind in workload() if kind == "tat_dev"]
    for pdf in pdfs:
        start = len(S.records)
        t0 = time.perf_counter()
        doc = app.open_document(pdf)
        open_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        app.build_visual_index(doc)
        emit(event="index_build", pdf=pdf.name, pages=doc.page_count, open_s=round(open_s, 4),
             build_s=round(time.perf_counter() - t0, 4), spans=S.take(start))


def mode_qa():
    data = WORK / "qa_data"
    shutil.rmtree(data, ignore_errors=True)
    data.mkdir(parents=True)
    prepare_store(data)
    emit(event="imports", import_visualdoc_s=round(IMPORT_S, 4), code=CODE)
    items = workload()
    # Cold start: from here to the first answer on a document never opened in this process.
    t_cold = time.perf_counter()
    app = new_app(data, gpu_encoder(data))
    app_s = time.perf_counter() - t_cold
    first_pdf, _, _ = items[0]
    first_q = "Cold-start question: what were the company's total net sales in its latest fiscal year?"
    t0 = time.perf_counter()
    doc = app.open_document(first_pdf)
    open_s = time.perf_counter() - t0
    answer, m = ask(app, doc, first_q, "b1", 0)
    emit(event="cold_start", process_to_ready_s=round(t_cold - T_PROCESS, 4), app_construct_s=round(app_s, 4),
         open_document_s=round(open_s, 4), first_answer_s=m["total_s"],
         cold_total_s=round(time.perf_counter() - t_cold, 4), spans=m["spans"])
    # Ingestion of the TAT-DQA documents (GPU index build), then warm-up of every document.
    docs = {first_pdf: doc}
    for pdf, _, kind in items:
        if pdf in docs:
            continue
        start = len(S.records)
        t0 = time.perf_counter()
        docs[pdf] = app.open_document(pdf)
        open_s = time.perf_counter() - t0
        build_s = None
        if not app.has_visual_index(docs[pdf]):
            t0 = time.perf_counter()
            app.build_visual_index(docs[pdf])
            build_s = round(time.perf_counter() - t0, 4)
        emit(event="ingest_qa", pdf=pdf.name, kind=kind, pages=docs[pdf].page_count, open_s=round(open_s, 4),
             index_build_s=build_s, spans=S.take(start))
    for pdf, d in docs.items():  # warm: index in memory, page text cached, query model loaded
        ROUTER["create"] = B1Model(lambda d=d: app.page_texts(d), 0)
        app.ask(d, "warm-up question for the performance profile")
    rng = random.Random(args.seed)
    for rep in range(1, args.reps + 1):  # rep 1: uncached answers; rep 2+: query and reply cache hits
        order = list(range(len(items)))
        rng.shuffle(order)
        for idx in order:
            pdf, question, kind = items[idx]
            for workflow in ("b1", "agent"):
                answer, m = ask(app, docs[pdf], question, workflow, idx)
                out = b1_outputs(answer) if workflow == "b1" else agent_outputs(answer)
                emit(event="answer", workflow=workflow, rep=rep, item=idx, kind=kind, pdf=pdf.name,
                     pages=docs[pdf].page_count, condition="uncached" if rep == 1 else "cache_hit",
                     reply_cache_hit=out.get("cache_hit") if workflow == "b1" else None, **m, outputs=out)


def mode_quote():
    """The fuzzy matcher on development page text: scores, windows and timings per case."""
    texts = {p.page: p.text for p in documents.extract_pages(
        REPO / "data/external/mmlongbench_doc/documents/AMAZON_2017_10K.pdf")}
    counts = {p: len(t.split()) for p, t in texts.items()}
    order = sorted(counts, key=counts.get)
    pages = {pct: order[int(pct / 100 * (len(order) - 1))] for pct in (25, 50, 90)}
    cases = []
    for pct, page in pages.items():
        words = texts[page].split()
        other = texts[order[(order.index(page) + 7) % len(order)]].split()
        for n in (5, 12, 30, 60, 120, 250):
            mid = max(0, len(words) // 2 - n // 2)
            verbatim = " ".join(words[mid:mid + n])
            cases.append((pct, page, "verbatim", verbatim))
            cases.append((pct, page, "one_typo", typo(verbatim[len(verbatim) // 2:]) if n <= 5 else
                          verbatim[: len(verbatim) // 2] + typo(verbatim[len(verbatim) // 2:])))
            cases.append((pct, page, "other_page", " ".join(other[:n])))
        for n in (8, 30, 60, 124):
            cases.append((pct, page, "dot_leader", "Item 7. Management's Discussion " + " ".join(["."] * n)))
    limit = {25: 254, 50: 124, 90: 60}  # dot leaders beyond these took minutes per call in v1.0.0 (Phase B)
    for pct, page, kind, quote in cases:
        if kind == "dot_leader" and quote.count(".") > limit[pct] + 2:
            continue
        if kind in ("one_typo", "other_page") and pct == 90 and len(quote.split()) > 60:
            continue  # minutes per call in v1.0.0
        t0 = time.perf_counter()
        score = citations.quote_match_score(quote, texts[page])
        s1 = time.perf_counter() - t0
        t0 = time.perf_counter()
        window = calculator._best_window(quote, texts[page])
        s2 = time.perf_counter() - t0
        emit(event="quote", page_pct=pct, page=page, page_words=counts[page], kind=kind, quote_words=len(quote.split()),
             quote_chars=len(quote), score=repr(score), window_sha=hashlib.sha256(window.encode()).hexdigest()[:16],
             match_s=round(s1, 6), window_s=round(s2, 6))
    # The calculator end to end: two operands, verbatim and near-verbatim quotes.
    for pct, page in pages.items():
        lines = operand_lines(texts[page])
        if len(lines) < 2:
            continue
        for kind in ("verbatim", "one_typo"):
            (qa, va), (qb, vb) = lines[0], lines[1]
            if kind == "one_typo":
                qa, qb = typo(qa), typo(qb)
            arguments = {"operands": [
                {"id": "a", "label": "a", "value": va, "unit": "USD", "scale": "millions", "period": "FY2017", "page": page, "quote": qa},
                {"id": "b", "label": "b", "value": vb, "unit": "USD", "scale": "millions", "period": "FY2017", "page": page, "quote": qb}],
                "expression": "a / b", "metric": None, "output_scale": None, "decimals": None}
            t0 = time.perf_counter()
            result = calculator.calculate(arguments, page_texts=texts, seen_pages=[page], calculation_id="c1")
            emit(event="calculate", page_pct=pct, page_words=counts[page], kind=kind, status=result.status,
                 result=result.result, checks=[[c.name, c.ok, c.detail] for c in result.checks],
                 s=round(time.perf_counter() - t0, 6))


def mode_lock():
    """How long a page render waits while another thread's B1 question is with a 3 s model."""
    import tempfile
    pdf = REPO / "data/external/mmlongbench_doc/documents/AMAZON_2017_10K.pdf"

    def slow(**request):
        time.sleep(3.0)
        payload = {"answer": "x", "cited_pages": [1], "evidence": []}
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)),
                                                        finish_reason="stop")], model="gpt-6-luna",
                               system_fingerprint=None, usage=usage(4000))
    for trial in range(5):
        with tempfile.TemporaryDirectory() as tmp:
            app = app_mod.B1App(data_dir=tmp, live=True, create=slow)
            doc = app.open_document(pdf)
            app.page_texts(doc)
            t0 = time.perf_counter()
            app.page_png(doc, 40 + trial)
            alone = time.perf_counter() - t0
            worker = threading.Thread(target=lambda: app.ask(doc, f"What was Amazon's net sales in 2017? ({trial})"))
            worker.start()
            time.sleep(1.5)  # inside the question (v1.0.0: still extracting or with the model; both hold the lock)
            t0 = time.perf_counter()
            app.page_png(doc, 50 + trial)
            during = time.perf_counter() - t0
            worker.join()
            emit(event="lock", trial=trial, render_alone_s=round(alone, 4), render_during_question_s=round(during, 4))


def mode_lifecycle():
    """Upload -> build index -> ask -> upload another -> build -> ask, repeatedly, in one process (the server)."""
    data = WORK / "lifecycle_data"
    shutil.rmtree(data, ignore_errors=True)
    data.mkdir(parents=True)
    app = new_app(data, gpu_encoder(data))
    pdfs = [Path(p) for p in args.pdf]
    for cycle in range(1, args.cycles + 1):
        for pdf in pdfs:
            step = {"cycle": cycle, "pdf": pdf.name}
            try:
                doc = app.save_upload(pdf.read_bytes(), pdf.name)
                if app.has_visual_index(doc):  # later cycles: rebuild to exercise the encoder again
                    app.store.path(visual_index.IndexKey(doc.sha256)).unlink()
                    app._indexes.pop(doc.sha256, None)
                t0 = time.perf_counter()
                job = app.start_index_job(doc)
                while job.state == "running":
                    time.sleep(0.2)
                emit(event="index_job", **step, state=job.state, error=(job.error or "")[:300], pages=doc.page_count,
                     s=round(time.perf_counter() - t0, 3))
                for k, q in enumerate(("What was total revenue?", "What was net income?",
                                       "How much cash was used in investing activities?")):
                    for workflow in ("b1", "agent"):
                        q_k = f"{q} [{cycle}]"
                        answer, m = ask(app, doc, q_k, workflow, k)
                        retr = answer.result.retriever if workflow == "b1" else answer.result.retriever
                        reason = (answer.result.fallback_reason if workflow == "b1"
                                  else answer.result.retrieval_fallback_reason)
                        emit(event="lifecycle_answer", **step, workflow=workflow, retriever=retr,
                             fallback=(reason or "")[:200], total_s=m["total_s"])
            except Exception as error:  # recorded, never hidden
                emit(event="lifecycle_error", **step, error=f"{type(error).__name__}: {str(error)[:300]}")


{"ingest": mode_ingest, "index": mode_index, "qa": mode_qa, "quote": mode_quote, "lock": mode_lock, "lifecycle": mode_lifecycle}[args.mode]()
emit(event="done", since_process_s=round(time.perf_counter() - T_PROCESS, 3))
