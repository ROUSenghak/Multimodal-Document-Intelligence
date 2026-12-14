"""The B1 application: ask a question about a PDF, get an answer with cited pages and quotes.

    PDF ──► 768-px page images ──► ColQwen2 MaxSim over every page ──► top k = 4 pages
        ──► one gpt-6-luna call, contract b1 (answer, cited pages, verbatim quotes)
        ──► citation check + grounding check

This is a thin service around the pinned modules. Retrieval, reading and verification are
``pipeline.answer_question_b1`` unchanged: E8 measured exactly that function, so the app
ships what was evaluated. The app adds only what a user needs around it:

- documents: content-addressed registration (SHA-256), the product's page cap, a guard
  that refuses the untouched MMLongBench-Doc test pool (AGENTS.md);
- the visual index (``visual_index``): ColQwen2 page embeddings stored under
  (PDF SHA-256, render profile, model revision). Without one, or without a query
  embedding, B1 falls back to BM25 and the reason is recorded in the result;
- BM25 (native text + OCR fallback) computed for every question and logged beside the
  primary ranking, as the B1 specification requires;
- spending guards: the reader profile's per-request check (``check_profiled_request``,
  run inside ``answer_question_b1`` before any call) bounded by the session's remaining
  budget, so a request that could exceed either ceiling is refused before it is sent;
- a persistent reply cache and an append-only run log in git-ignored ``data/cache/app/``.

Grounding (quotes found on the cited page, numbers present) is shown as a trust signal
for the reader of the answer. It is not a correctness signal (E8 found it anti-predictive)
and nothing here uses it to retry or repair an answer. There is no adaptive retrieval:
E9 is testing that; ``k`` is the only retrieval parameter.

Offline by default: ``OfflineB1Reader`` returns a clearly labelled placeholder and calls
no model. ``--live`` calls the paid OpenAI API and needs ``OPENAI_API_KEY`` exported in
the environment (``.env`` is never read).

    python -m visualdoc.app ask data/documents/ch2.pdf "What does Cromwell's rule say?"
    python -m visualdoc.app index data/external/mmlongbench_doc/documents/watch_d.pdf --from-e5-cache
    python -m visualdoc.app serve
"""

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from .agent import AgentLimits, AgentResult, BudgetRefused, run_agent
from .answering import LUNA_PROFILE, check_profiled_request, profiled_request_fingerprint
from .documents import (OCR_MAX_WORKERS, OCR_MIN_NATIVE_WORDS, PageTextStore, fiscal_period_definitions,
                        fiscal_period_note, ocr_page_texts, open_pdf, page_text, render_pages, sha256_file,
                        text_layer_garbled)
from .pipeline import B1Result, Budget, JsonlReplyCache, Step, answer_question_b1
from .retrieval import BM25Index, CachedVisualIndex
from .tools import ZoomResult, zoom_region
from .visual_index import (
    REPO_ROOT,
    ColQwen2Encoder,
    IndexKey,
    StoreQueryEncoder,
    VisualIndexStore,
    atomic_write_bytes,
    cpu_quota,
    import_e5_document,
    import_e5_queries,
)

DEFAULT_DATA_DIR = REPO_ROOT / "data" / "cache" / "app"  # git-ignored (data/cache/)
DEFAULT_E5_CACHE = REPO_ROOT / "data" / "cache" / "e5" / "colqwen2-v1.0-hf@ddc07d2317c8" / "af02fac2cb9b"
LOCAL_DOCUMENTS_DIR = REPO_ROOT / "data" / "documents"
MMLB_DOCUMENTS_DIR = REPO_ROOT / "data" / "external" / "mmlongbench_doc" / "documents"

# The 20 MMLongBench-Doc documents used in E0-E7 (6 development + 14 E5 held-out), i.e. the
# doc_id set of experiments/frozen/e5/tables/rankings.parquet (a test checks the equality).
# Every other MMLongBench-Doc document is the untouched test pool: no system output for it.
DEVELOPMENT_DOCUMENTS = frozenset({
    "2210.02442v1.pdf",
    "PG_2020.05.21_International-Cooperation-COVID_FINAL.pdf",
    "bdf54dxa.pdf",
    "earlybird-110722143746-phpapp02_95.pdf",
    "germanwingsdigitalcrisisanalysis-150403064828-conversion-gate01_95.pdf",
    "watch_d.pdf",
    "11-21-16-Updated-Post-Election-Release.pdf",
    "2021-Apple-Catalog.pdf",
    "2310.05634v2.pdf",
    "2312.10997v5.pdf",
    "3276a5b991c49cf5f9a4af0f7d6fce67.pdf",
    "AMAZON_2017_10K.pdf",
    "COSTCO_2021_10K.pdf",
    "Macbook_air.pdf",
    "NUS-Business-School-BBA-Brochure-2024.pdf",
    "SAO-StudentSupport_Guidebook-Content.pdf",
    "chapter8-geneticscompatibilitymode-141214140247-conversion-gate02_95.pdf",
    "ddoseattle-150627210357-lva1-app6891_95.pdf",
    "e639029d16094ea71d964e2fb953952b.pdf",
    "efd88e41c5f2606c57929cac6c1c0605.pdf",
})

B1_K = 4  # E6 read 4 pages for 105/118 questions; E8 read the top 4 of the ColQwen2 ranking
MAX_K = 10  # an upper bound on the one retrieval parameter, to keep cost and latency bounded
MAX_PDF_PAGES = 200  # B1 product contract: "up to about 200 pages (a configuration value)"
MAX_QUESTION_CHARS = 2_000
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
# A 4-page B1 request is bounded by about $0.0008 at list price (E8: 4,013 prompt tokens + 800 output).
# These ceilings stop configuration or price mistakes; lower them to cap spending more tightly.
PER_REQUEST_CEILING_USD = 0.01
SESSION_CEILING_USD = 0.10
# Live client settings, as in the notebooks' executors: no silent retry (each retry could be billed while
# the session is charged once) and a bounded wait.
OPENAI_MAX_RETRIES = 0
OPENAI_TIMEOUT_S = 120
# v1.1.0, condition C2: a B1 question's deadline (its one model call's client timeout). v1.0.x waited up to 120 s.
# The agent's deadline is AgentLimits.max_seconds (45 s).
B1_DEADLINE_S = 20.0


class DeadlineExceeded(RuntimeError):
    """A question ran out of time before its model call could be sent (v1.1.0)."""


class Cancelled(RuntimeError):
    """The user stopped the question before its model call was sent (v1.1.0)."""


def with_timeout(create: Callable[..., Any], seconds: float) -> Callable[..., Any]:
    """``create`` with its client timeout capped at ``seconds`` when it is an OpenAI client method; else unchanged.

    The request itself is unchanged (fingerprints and caches are not affected); only the HTTP wait is bounded.
    """
    resource = getattr(create, "__self__", None)
    if resource is not None and hasattr(resource, "with_options"):
        return resource.with_options(timeout=max(0.1, min(OPENAI_TIMEOUT_S, seconds))).create
    return create

# Every MMLongBench-Doc document name (revision 2ff6aa92...), read from the doc_id column only, and the
# SHA-256 of the pool PDFs whose bytes were on disk. A test pins this file's SHA-256.
BENCHMARK_DOCUMENTS_FILE = REPO_ROOT / "resources" / "mmlongbench_doc_documents.json"
_BENCHMARK = json.loads(BENCHMARK_DOCUMENTS_FILE.read_text())
BENCHMARK_DOCUMENTS = frozenset(_BENCHMARK["documents"])
if not DEVELOPMENT_DOCUMENTS <= BENCHMARK_DOCUMENTS:
    raise RuntimeError(f"{BENCHMARK_DOCUMENTS_FILE.name} does not list the 20 development documents")
POOL_DOCUMENTS = BENCHMARK_DOCUMENTS - DEVELOPMENT_DOCUMENTS  # 115 documents: the untouched test pool
POOL_PDF_SHA256 = frozenset(_BENCHMARK["pool_pdf_sha256"].values())


class CostRefused(ValueError):
    """A request was refused before any model call because it could exceed a spending ceiling."""


class PoolDocumentRefused(PermissionError):
    """The document belongs to the untouched MMLongBench-Doc test pool."""


def is_test_pool_document(name: str) -> bool:
    """True for any MMLongBench-Doc document name outside the 20 development documents, on disk or not.

    The check is by name (plus, in ``open_document``, by SHA-256 for the few pool PDFs whose
    bytes were on disk). A renamed copy of a pool PDF that was never hashed is not recognised;
    the final-evaluation protocol remains the safeguard.
    """
    return name in POOL_DOCUMENTS


def openai_b1_create() -> Callable[..., Any]:
    """The paid client's ``create``, with no automatic retry and a 120 s timeout (the notebooks' settings)."""
    if not os.environ.get("OPENAI_API_KEY"):  # exported in the environment; .env files are never read here
        raise RuntimeError("live mode needs OPENAI_API_KEY in the environment (paid calls to gpt-6-luna)")
    try:
        from openai import OpenAI  # imported only for live runs
    except ImportError as error:
        raise RuntimeError(f"live mode needs the openai package (visualdoc-ai[llm]): {error}") from error
    return OpenAI(max_retries=OPENAI_MAX_RETRIES, timeout=OPENAI_TIMEOUT_S).chat.completions.create


@dataclass(frozen=True)
class Document:
    sha256: str  # content key: the same bytes under another name are the same document
    path: Path
    name: str
    page_count: int
    born_digital: bool  # every page has >= 30 native words
    ocr_pages: tuple[int, ...]  # pages read by OCR (image-only: best effort, flagged in the output)


@dataclass(frozen=True)
class AppAnswer:
    """One answered question: the B1 result plus what the user and the log need around it."""

    result: B1Result
    document: Document
    mode: str  # "offline" (placeholder reader) or "live"
    bm25_pages: list[int]  # BM25 top k, logged beside the primary ranking
    ocr_supplied_pages: list[int]  # supplied pages whose text came from OCR (image-only pages)
    charged_usd: float  # upper bound charged to the session (0 offline and on a cache hit)
    observed_usd: float | None  # list-price cost from the reply's token usage, when the API reported it
    session_spent_usd: float
    session_ceiling_usd: float
    identity_warning: str | None

    @property
    def offline(self) -> bool:
        return self.mode == "offline"

    def to_dict(self) -> dict[str, Any]:
        document = asdict(self.document)
        document["path"] = str(self.document.path)
        return {
            "mode": self.mode,
            "offline_placeholder": self.offline,
            "document": document,
            "bm25_pages": self.bm25_pages,
            "ocr_supplied_pages": self.ocr_supplied_pages,
            "charged_usd": self.charged_usd,
            "observed_usd": self.observed_usd,
            "session_spent_usd": self.session_spent_usd,
            "session_ceiling_usd": self.session_ceiling_usd,
            "identity_warning": self.identity_warning,
            "max_output_tokens": LUNA_PROFILE.max_output_tokens,
            "result": self.result.to_dict(),
        }


class OfflineB1Reader:
    """Stand-in for gpt-6-luna under contract b1: no network, no model, a placeholder answer.

    It cites the first page it was given and quotes that page's first words, so the citation
    and grounding checks run on a reply of the right shape. Nothing it returns is a result.
    """

    ANSWER = "OFFLINE PLACEHOLDER: no model was called"
    SERVED_MODEL = "offline-placeholder"
    PAGE_TAG = re.compile(r"\[Page (\d+)\]")

    def __init__(self, page_texts: dict[int, str] | None = None):
        self.page_texts = page_texts or {}
        self.requests: list[dict] = []

    def __call__(self, **request):
        self.requests.append(request)
        tags = [int(match.group(1)) for part in request["messages"][1]["content"] if part["type"] == "text"
                for match in [self.PAGE_TAG.fullmatch(part["text"])] if match]
        quote = " ".join(self.page_texts.get(tags[0], "").split()[:12])
        payload = {"answer": self.ANSWER, "cited_pages": tags[:1], "evidence": [{"page": tags[0], "quote": quote}] if quote else []}
        message = SimpleNamespace(content=json.dumps(payload))
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                               model=self.SERVED_MODEL, system_fingerprint=None, usage=None)


class AppReplyCache(JsonlReplyCache):
    """The pipeline's persistent reply cache, minus failed replies: a parse error is retried, never replayed."""

    def put(self, fingerprint, reply):
        if reply.error is None:
            super().put(fingerprint, reply)


class UnavailableRetriever:
    """Takes the visual retriever's place when it cannot run; answer_question_b1 records why and uses BM25."""

    name = "visual"

    def __init__(self, reason: str):
        self.reason = reason

    def rank(self, question: str):
        raise RuntimeError(self.reason)


class OfflineAgentReader:
    """Stand-in for gpt-6-luna in agent mode: no network, no model, a placeholder episode.

    It extracts the text of the first warm-start page, then finishes with a placeholder answer
    citing that page and quoting its first words. It exercises the loop, the tools, the checks
    and the trace offline; nothing it returns is a result.
    """

    ANSWER = OfflineB1Reader.ANSWER
    SERVED_MODEL = OfflineB1Reader.SERVED_MODEL

    def __init__(self, page_texts: dict[int, str]):
        self.page_texts = page_texts
        self.requests: list[dict] = []

    def __call__(self, **request):
        self.requests.append(request)
        first = request["messages"][1]["content"]
        page = next(int(m.group(1)) for part in first if part["type"] == "text"
                    for m in [OfflineB1Reader.PAGE_TAG.fullmatch(part["text"])] if m)
        forced = request["tool_choice"] != "required"
        if len(self.requests) == 1 and not forced:
            name, args = "extract_text", {"page": page}
        else:
            quote = " ".join(self.page_texts.get(page, "").split()[:12])
            name, args = "finish", {"answer": self.ANSWER, "cited_pages": [page] if quote else [],
                                    "evidence": [{"page": page, "quote": quote}] if quote else [], "calculation_id": None}
            if not quote:
                args["answer"] = "Not answerable"
        call = SimpleNamespace(id=f"offline_{len(self.requests)}", type="function",
                               function=SimpleNamespace(name=name, arguments=json.dumps(args)))
        message = SimpleNamespace(content=None, tool_calls=[call])
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
                               model=self.SERVED_MODEL, system_fingerprint=None, usage=None)


class AppAgentDocument:
    """The agent's page access for one registered document (``agent.AgentDocument``)."""

    def __init__(self, app: "B1App", document: Document, retriever: Any):
        self.app, self.document, self.retriever = app, document, retriever
        self.page_count = document.page_count
        self.zoom_results: list[ZoomResult] = []

    def page_png(self, page: int) -> bytes:
        return self.app.page_png(self.document, page)

    def page_texts(self) -> dict[int, str]:
        return self.app.page_texts(self.document)

    def ocr_pages(self) -> frozenset[int]:
        return frozenset(self.document.ocr_pages)

    def search(self, query: str) -> tuple[list[tuple[int, float]], str, str | None]:
        """ColQwen2 over the document's index; BM25 over the page text when the visual path cannot run (reason given)."""
        try:
            return self.retriever.rank(query), "visual", None
        except (OSError, RuntimeError) as error:
            return BM25Index(self.page_texts()).rank(query), "bm25", f"{type(error).__name__}: {error}"

    def zoom(self, page: int, box: Any) -> ZoomResult:
        with self.app._pdf_lock:
            result = zoom_region(self.document.path, page, box)
        self.app.save_zoom(result)
        return result


@dataclass(frozen=True)
class AgentAnswer:
    """One agent episode with what the user and the log need around it."""

    result: AgentResult
    document: Document
    mode: str
    bm25_pages: list[int]
    charged_usd: float  # upper bounds charged to the session (0 offline)
    observed_usd: float | None
    session_spent_usd: float
    session_ceiling_usd: float
    identity_warning: str | None
    b1_fallback: AppAnswer | None  # B1's answer, when the episode stopped on an API error and B1 could still run
    b1_fallback_error: str | None = None  # why that B1 fallback failed too, if it did

    @property
    def offline(self) -> bool:
        return self.mode == "offline"

    def to_dict(self) -> dict[str, Any]:
        document = asdict(self.document)
        document["path"] = str(self.document.path)
        return {
            "mode": self.mode,
            "workflow": "agent",
            "offline_placeholder": self.offline,
            "document": document,
            "bm25_pages": self.bm25_pages,
            "charged_usd": self.charged_usd,
            "observed_usd": self.observed_usd,
            "session_spent_usd": self.session_spent_usd,
            "session_ceiling_usd": self.session_ceiling_usd,
            "identity_warning": self.identity_warning,
            "result": self.result.to_dict(),
            "fallback": self.b1_fallback.to_dict() if self.b1_fallback is not None else None,
            "fallback_error": self.b1_fallback_error,
        }


@dataclass
class IndexJob:
    """A visual-index build running in a background thread (one at a time per app)."""

    document_sha256: str
    name: str
    pages: int
    state: str = "running"  # running, done, failed
    stage: str = "starting"
    done: int = 0
    total: int = 0
    error: str | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None

    def describe(self) -> dict[str, Any]:
        elapsed = (self.finished or time.time()) - self.started
        return {"document_sha256": self.document_sha256, "name": self.name, "pages": self.pages, "state": self.state,
                "stage": self.stage, "done": self.done, "total": self.total, "error": self.error,
                "elapsed_s": round(elapsed, 1)}


class _LockedEncoder:
    """The live encoder shared by index jobs (blocking) and query encoding (non-blocking).

    A question asked while a long index job holds the encoder does not wait for it: query
    encoding raises RuntimeError, which the retrieval code records as the reason for falling
    back to BM25.
    """

    def __init__(self, encoder: Any):
        self.encoder, self.lock = encoder, threading.Lock()

    def encode_query(self, question: str):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("the ColQwen2 encoder is busy building a visual index; try again when it has finished")
        try:
            return self.encoder.encode_query(question)
        finally:
            self.lock.release()

    def encode_pages(self, pngs, progress=None):
        import inspect

        parameters = inspect.signature(self.encoder.encode_pages).parameters
        accepts = "progress" in parameters or any(p.kind is p.VAR_KEYWORD for p in parameters.values())
        with self.lock:  # an encoder without progress reporting still works; the job then shows no page counts
            return self.encoder.encode_pages(pngs, **({"progress": progress} if progress and accepts else {}))

    def describe(self):
        return self.encoder.describe()


class B1App:
    """The B1 service used by the CLI and the web UI. One instance is one session (one spend ledger)."""

    def __init__(
        self,
        *,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        live: bool = False,
        create: Callable[..., Any] | None = None,
        encoder: Any | None = None,
        k: int = B1_K,
        per_request_ceiling_usd: float = PER_REQUEST_CEILING_USD,
        session_ceiling_usd: float = SESSION_CEILING_USD,
        max_pages: int = MAX_PDF_PAGES,
        max_upload_bytes: int = MAX_UPLOAD_BYTES,
        ocr_workers: int | None = None,
    ):
        for name, value in (("per_request_ceiling_usd", per_request_ceiling_usd), ("session_ceiling_usd", session_ceiling_usd)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < float("inf"):
                raise ValueError(f"{name} must be a positive number of USD")
        self.k = self._checked_k(k)
        self.live = bool(live)
        if self.live and create is None:
            create = openai_b1_create()
        # Live: the API's create (or a test's mock). Offline: never used; a placeholder reader answers instead.
        self.create = create if self.live else None
        self.mode = "live" if self.live else "offline"
        self.data_dir = Path(data_dir)
        self.store = VisualIndexStore(self.data_dir / "visual_index")
        # v1.3.1 (P5, P6): page texts stored on disk by PDF SHA-256 and text policy; OCR by a few processes, never
        # more than the container's CPU quota (os.cpu_count() reports the host's CPUs, not the quota).
        self.text_store = PageTextStore(self.data_dir / "page_text")
        if ocr_workers is not None and (isinstance(ocr_workers, bool) or not isinstance(ocr_workers, int) or ocr_workers < 1):
            raise ValueError("ocr_workers must be a positive integer")
        self.ocr_workers = ocr_workers if ocr_workers is not None else min(OCR_MAX_WORKERS, cpu_quota())
        self.text_stats: dict[str, dict[str, Any]] = {}  # per document: cache status, timings, OCR workers
        self.encoder = _LockedEncoder(encoder) if encoder is not None else None
        # The encoder condition this app's indexes must come from ("e5" unless a declared alternative is in use).
        self.encoder_condition = getattr(encoder, "condition", "e5") if encoder is not None else "e5"
        # PyMuPDF is not thread-safe, and an index job renders pages in a background thread: every PDF read or
        # render in this app goes through this lock (re-entrant, so helpers may nest). v1.0.1: it is held only
        # while PyMuPDF runs, never across a model call.
        self._pdf_lock = threading.RLock()
        # One question at a time per app (v1.0.1, explicit): the spend ledger, the reply cache and the attempt
        # records assume it. In v1.0.0 B1 questions were serialised as a side effect of holding the PDF lock.
        self._question_lock = threading.RLock()
        self.agent_limits = AgentLimits()
        self.index_jobs: dict[str, IndexJob] = {}
        self._jobs_lock = threading.Lock()
        self._spend_lock = threading.Lock()
        self.per_request_ceiling_usd = float(per_request_ceiling_usd)
        self.session_ceiling_usd = float(session_ceiling_usd)
        self.max_pages, self.max_upload_bytes = max_pages, max_upload_bytes
        # Offline placeholders and live replies never share a cache file: the request fingerprint is the same.
        cache_name = f"replies_live_{LUNA_PROFILE.model}.jsonl" if self.live else "replies_offline.jsonl"
        self.cache = AppReplyCache(self.data_dir / cache_name)
        self.run_log_path = self.data_dir / "run_log.jsonl"
        self.spent_usd = 0.0
        self.served_identity: tuple | None = None
        self._question = ""
        self.documents: dict[str, Document] = {}
        self._texts: dict[str, dict[int, str]] = {}
        self._native: dict[str, list] = {}  # native pass of open_document (PageText per page), until page_texts() takes it
        self._text_lock = threading.Lock()  # one extraction per document, even with several readers
        self._fiscal_notes: dict[str, str | None] = {}  # v1.3.0: the reader's fiscal-period note, per document
        self._indexes: OrderedDict[str, dict] = OrderedDict()  # a few documents' embeddings in memory
        self._thumbnails: OrderedDict[tuple[str, int], bytes] = OrderedDict()

    @staticmethod
    def _checked_k(k: Any) -> int:
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_K:
            raise ValueError(f"k must be an integer from 1 to {MAX_K} (B1 uses {B1_K})")
        return k

    # --- documents ---------------------------------------------------------------------------------

    def open_document(self, path: str | Path, *, display_name: str | None = None) -> Document:
        """Validate and register a PDF; refuses the test pool, encrypted files and documents over the page cap."""
        path = Path(path).resolve()  # one spelling per file, so the UI lists it once
        name = display_name or path.name
        refusal = f"{name} is in the untouched MMLongBench-Doc test pool: no system output until the final-evaluation " \
                  "specification is approved (AGENTS.md)"
        if is_test_pool_document(path.name) or is_test_pool_document(name):
            raise PoolDocumentRefused(refusal)
        sha256 = sha256_file(path) if path.is_file() else None
        if sha256 in POOL_PDF_SHA256:  # a renamed copy of a hashed pool PDF
            raise PoolDocumentRefused(refusal)
        started = time.perf_counter()
        with self._pdf_lock:
            with open_pdf(path) as pdf:  # clear errors for missing, corrupt or encrypted files
                page_count = pdf.page_count
                if page_count == 0:
                    raise ValueError(f"{name} has no pages")
                if page_count > self.max_pages:  # checked before any page text is read
                    raise ValueError(f"{name} has {page_count} pages; this app accepts up to {self.max_pages}")
                # v1.3.1 (P5): a stored text for this content and text policy replaces the native pass and the OCR.
                stored, status = (None, "in memory") if sha256 in self._texts else self.text_store.load(sha256, page_count)
                native = None
                if stored is None and sha256 not in self._texts:
                    # One pass over the native text layer (no OCR): the profile below, and the native text kept
                    # for page_texts(), which then runs OCR only on the pages that need it (v1.0.1).
                    native = [page_text(page, ocr_min_native_words=0, ocr_garbled=False) for page in pdf]
        if stored is not None:
            ocr_pages = tuple(item.page for item in stored if item.ocr_used)
            self._texts[sha256] = {item.page: item.text for item in stored}
            self._native.pop(sha256, None)
        elif native is not None:
            # OCR: too few native words, or (v1.3.0, C6) an unreadable text layer.
            ocr_pages = tuple(item.page for item in native
                              if item.native_words < OCR_MIN_NATIVE_WORDS or text_layer_garbled(item.text))
            self._native[sha256] = native
        else:  # already extracted in this session
            ocr_pages = self.documents[sha256].ocr_pages
        born_digital = not ocr_pages
        document = Document(sha256, path, name, page_count, born_digital, ocr_pages)
        self.documents[document.sha256] = document
        self.text_stats[sha256] = {"text_cache": status, "open_s": round(time.perf_counter() - started, 3),
                                   "pages": page_count, "ocr_pages": len(ocr_pages)}
        return document

    def save_upload(self, data: bytes, filename: str) -> Document:
        """Store uploaded PDF bytes under their SHA-256 (identical uploads share one file) and register them."""
        if len(data) > self.max_upload_bytes:
            raise ValueError(f"the upload has {len(data):,} bytes; the limit is {self.max_upload_bytes:,}")
        if not data.startswith(b"%PDF-"):
            raise ValueError("the upload is not a PDF")
        name = Path(str(filename or "upload.pdf")).name[:200]  # display only; never used as a path
        if is_test_pool_document(name):
            raise PoolDocumentRefused(f"{name} is in the untouched MMLongBench-Doc test pool")
        path = self.data_dir / "uploads" / f"{hashlib.sha256(data).hexdigest()}.pdf"
        created = not path.is_file()
        if created:
            atomic_write_bytes(path, data)
        try:
            return self.open_document(path, display_name=name)
        except Exception:
            if created:  # a refused upload (corrupt, encrypted, too long, pool) is not kept
                path.unlink(missing_ok=True)
            raise

    def library(self) -> dict[str, Path]:
        """PDFs offered by the UI: the project's own documents and the development MMLongBench-Doc documents."""
        choices = {path.name: path for path in sorted(LOCAL_DOCUMENTS_DIR.glob("*.pdf"))}
        for name in sorted(DEVELOPMENT_DOCUMENTS):
            if (MMLB_DOCUMENTS_DIR / name).is_file():
                choices[name] = MMLB_DOCUMENTS_DIR / name
        return choices

    def page_texts(self, document: Document) -> dict[int, str]:
        """Page text by the frozen policy (native layer; OCR below 30 words or, v1.3.0, a garbled layer), once per document.

        Keyed by the document's SHA-256 (content, not path). It equals ``extract_pages(document.path)``: native pages
        reuse the text read by ``open_document``; only the pages that need OCR are read again, by the same
        ``page_text`` function, in up to ``ocr_workers`` processes (v1.3.1, P6). The result is stored on disk
        (v1.3.1, P5) and read back by the next ``open_document`` of the same content under the same text policy.
        """
        with self._text_lock:
            if document.sha256 not in self._texts:
                started = time.perf_counter()
                native = self._native.pop(document.sha256, None)
                stored, status = (None, "miss") if native is not None else \
                    self.text_store.load(document.sha256, document.page_count)
                if stored is not None:
                    pages = stored
                else:
                    if native is None or len(native) != document.page_count:
                        with self._pdf_lock, open_pdf(document.path) as pdf:
                            native = [page_text(page, ocr_min_native_words=0, ocr_garbled=False) for page in pdf]
                    need = [item.page for item in native
                            if item.native_words < OCR_MIN_NATIVE_WORDS or text_layer_garbled(item.text)]
                    native_s = time.perf_counter() - started
                    ocr, workers = ({}, 0) if not need else ocr_page_texts(document.path, need, workers=self.ocr_workers)
                    pages = [ocr.get(item.page, item) for item in native]
                    self.text_store.save(document.sha256, pages)
                    self.text_stats.setdefault(document.sha256, {}).update(
                        {"ocr_s": round(time.perf_counter() - started - native_s, 3), "ocr_pages": len(need),
                         "ocr_workers": workers})
                self._texts[document.sha256] = {item.page: item.text for item in pages}
                self.text_stats.setdefault(document.sha256, {}).update(
                    {"page_texts_s": round(time.perf_counter() - started, 3), "text_cache_at_extraction": status})
            return self._texts[document.sha256]

    def fiscal_note(self, document: Document) -> str | None:
        """The document's own fiscal-period definitions as a note for the reader (v1.3.0, C5); None when it has none."""
        if document.sha256 not in self._fiscal_notes:
            definitions = fiscal_period_definitions(self.page_texts(document))
            self._fiscal_notes[document.sha256] = fiscal_period_note(definitions)
        return self._fiscal_notes[document.sha256]

    def page_png(self, document: Document, page: int) -> bytes:
        """The 768-px page image the reader receives (for thumbnails); a few are kept in memory."""
        key = (document.sha256, page)
        with self._pdf_lock:  # the cache too: B1 questions render through here since v1.0.1, beside other readers
            png = self._thumbnails.get(key)
            if png is None:
                png = self._thumbnails[key] = render_pages(document.path, [page])[page]
                while len(self._thumbnails) > 32:
                    self._thumbnails.popitem(last=False)
            return png

    # --- visual index ------------------------------------------------------------------------------

    def build_visual_index(self, document: Document, *, e5_cache_dir: str | Path | None = None,
                           progress: Callable[[str, int, int], None] | None = None) -> IndexKey:
        """Create the document's visual index from the E5 cache, or with the encoder this app was given."""
        if e5_cache_dir is not None:
            with self._pdf_lock:
                key = import_e5_document(document.path, e5_cache_dir, self.store)
            import_e5_queries(e5_cache_dir, self.store)
        else:
            if self.encoder is None:
                raise RuntimeError("no encoder: use --from-e5-cache (development documents) or --load-encoder "
                                   "(loads the 4.4 GB ColQwen2 checkpoint)")
            if progress:
                progress("rendering", 0, document.page_count)
            with self._pdf_lock:  # rendering is quick; the long encoding below runs without the lock
                images = render_pages(document.path, list(range(1, document.page_count + 1)))
            embeddings = self.encoder.encode_pages(images, **({"progress": progress} if progress else {}))
            key = IndexKey(document.sha256)
            self.store.save(key, embeddings, png_sha256={p: hashlib.sha256(png).hexdigest() for p, png in images.items()},
                            encoder=self.encoder.describe())
        self._indexes.pop(document.sha256, None)
        return key

    def visual_retriever(self, document: Document) -> CachedVisualIndex | UnavailableRetriever:
        """ColQwen2 MaxSim over the stored page embeddings, or a stand-in that states why it is unavailable."""
        if document.sha256 not in self._indexes:
            key = IndexKey(document.sha256)
            pages = self.store.load(key)  # IndexKeyMismatch (a ValueError) propagates: never reuse a wrong index
            if pages is None:
                return UnavailableRetriever(
                    f"no visual index for this PDF (sha256 {document.sha256[:12]}, {key.render_profile}, "
                    f"{key.model_id}@{key.model_revision[:12]}); build it with "
                    "`python -m visualdoc.app index <pdf> --from-e5-cache` or `--load-encoder`"
                )
            if len(pages) != document.page_count:
                raise ValueError(f"the visual index has {len(pages)} pages, the PDF {document.page_count}")
            stored = self.store.stored_encoder(key).get("condition", "e5")
            if stored != self.encoder_condition:  # never mix embeddings of two encoder conditions silently
                return UnavailableRetriever(f"the visual index was built under encoder condition {stored!r}, this app "
                                            f"runs {self.encoder_condition!r}; rebuild it or start the app with "
                                            f"--encoder-condition {stored}")
            self._indexes[document.sha256] = pages
            while len(self._indexes) > 4:  # about 80 MB per 200-page document in float32
                self._indexes.popitem(last=False)
        return CachedVisualIndex(self._indexes[document.sha256], StoreQueryEncoder(self.store, self.encoder))

    def has_visual_index(self, document: Document) -> bool:
        return self.store.path(IndexKey(document.sha256)).is_file()

    def start_index_job(self, document: Document) -> IndexJob:
        """Build the document's visual index in a background thread; one job at a time."""
        if self.encoder is None:
            raise RuntimeError("no encoder: start the app with --load-encoder to build visual indexes")
        with self._jobs_lock:
            if any(job.state == "running" for job in self.index_jobs.values()):
                raise RuntimeError("another visual index is being built; wait for it to finish")
            job = IndexJob(document.sha256, document.name, document.page_count)
            self.index_jobs[document.sha256] = job

        def progress(stage: str, done: int, total: int) -> None:
            job.stage, job.done, job.total = stage, done, total

        def work() -> None:
            try:
                self.build_visual_index(document, progress=progress)
                job.state, job.stage = "done", "done"
            except Exception as error:  # shown on the page and in the log; the app keeps answering with BM25
                job.state, job.error = "failed", f"{type(error).__name__}: {error}"
            job.finished = time.time()
            self._log({"record": "index_job", **job.describe()})

        threading.Thread(target=work, name=f"index-{document.sha256[:8]}", daemon=True).start()
        return job

    def save_zoom(self, zoom: ZoomResult) -> Path:
        """Keep a zoom crop on disk (content-addressed) so the page can show it beside the trace."""
        path = self.data_dir / "zooms" / f"{zoom.sha256}.png"
        if not path.is_file():
            atomic_write_bytes(path, zoom.png)
        return path

    def zoom_png(self, sha256: str) -> bytes:
        if not re.fullmatch(r"[0-9a-f]{64}", sha256 or ""):
            raise ValueError("not a zoom identifier")
        path = self.data_dir / "zooms" / f"{sha256}.png"
        if not path.is_file():
            raise FileNotFoundError("no such zoom crop")
        return path.read_bytes()

    # --- asking ------------------------------------------------------------------------------------

    def ask(self, document: Document | str | Path, question: str, *, k: int | None = None, cancel: Any = None) -> AppAnswer:
        """B1 on one question: retrieve once, read once, verify once, under the per-request and session ceilings.

        v1.1.0: the model call must return within ``B1_DEADLINE_S`` of the start; ``cancel`` (an Event) stops the
        question before the call is sent (a call already sent cannot be recalled, and stays charged).
        """
        with self._question_lock:
            return self._ask(document, question, k=k, cancel=cancel)

    def _ask(self, document: Document | str | Path, question: str, *, k: int | None = None, cancel: Any = None) -> AppAnswer:
        question_started = time.perf_counter()
        document = document if isinstance(document, Document) else self.open_document(document)
        question = str(question)
        if not question.strip():
            raise ValueError("the question is empty")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"the question has {len(question):,} characters; the limit is {MAX_QUESTION_CHARS:,}")
        k = self.k if k is None else self._checked_k(k)
        remaining = round(self.session_ceiling_usd - self.spent_usd, 9)
        if remaining <= 0:
            raise CostRefused(f"session ceiling reached (${self.spent_usd:.6f} of ${self.session_ceiling_usd:.2f}); no call made")
        # The pinned per-request check (check_profiled_request) enforces Budget.max_usd before any call;
        # giving it the smaller of the two limits makes it enforce the session ceiling as well.
        budget = Budget(max_calls=1, max_pages=k, max_usd=min(self.per_request_ceiling_usd, remaining))

        texts = self.page_texts(document)
        started = time.perf_counter()
        bm25_pages = [page for page, _ in BM25Index(texts).rank(question)[:k]]
        bm25_step = Step(
            action="baseline_retrieve",
            inputs={"retriever": "bm25", "k": k},
            output={"pages": bm25_pages, "role": "logged beside the primary ranking; used only on fallback"},
            usd=0.0,
            latency_s=time.perf_counter() - started,
        )
        def send(**request):
            if cancel is not None and cancel.is_set():
                raise Cancelled("stopped by the user before the model call; nothing was sent")
            remaining = B1_DEADLINE_S - (time.perf_counter() - question_started)
            if remaining < 1.0:
                raise DeadlineExceeded(f"the question's {B1_DEADLINE_S:.0f} s were used before the model call; nothing was sent")
            return self._send_live(_timeout=remaining, **request)

        create = send if self.live else OfflineB1Reader(texts)
        spent_before = self.spent_usd
        self._question = question  # for the attempt record written just before a live send
        try:  # the pipeline opens no PDF itself: cached page text, and renders through page_png (PDF lock inside)
            result = answer_question_b1(document.path, question, create,
                                        primary_retriever=self.visual_retriever(document), k=k, budget=budget,
                                        cache=self.cache, page_texts=texts, reader_note=self.fiscal_note(document),
                                        render=lambda pages: {page: self.page_png(document, page) for page in pages})
        except ValueError as error:
            if "per-request ceiling" in str(error):
                raise CostRefused(f"refused before any model call: {error} (per-request ceiling "
                                  f"${self.per_request_ceiling_usd:.6f}, session remaining ${remaining:.6f})") from error
            raise
        retrieve, read, verify = result.trace
        if not self.live:  # nothing was spent: the read step's upper bound is not reported as spend
            read = replace(read, usd=0.0)
        result = replace(result, trace=(retrieve, read, verify, bm25_step))

        reply = result.reply
        observed = None
        if self.live and not result.cache_hit and reply.prompt_tokens is not None and reply.completion_tokens is not None:
            observed = round((reply.prompt_tokens * LUNA_PROFILE.usd_per_1m_input
                              + reply.completion_tokens * LUNA_PROFILE.usd_per_1m_output) / 1e6, 9)
            charged_so_far = self.spent_usd - spent_before
            if observed > charged_so_far:  # the bound was too low (it should not be): charge the difference
                self.spent_usd = round(self.spent_usd + observed - charged_so_far, 9)
        charged = round(self.spent_usd - spent_before, 9)  # 0 offline and on a cache hit
        identity_warning = self._identity_warning(result)
        self._log({"record": "answer", "mode": self.mode, "charged_usd": charged, "observed_usd": observed,
                   "session_spent_usd": self.spent_usd, "document_sha256": document.sha256,
                   "identity_warning": identity_warning, **result.to_dict()})
        return AppAnswer(
            result=result,
            document=document,
            mode=self.mode,
            bm25_pages=bm25_pages,
            ocr_supplied_pages=[page for page in result.supplied_pages if page in document.ocr_pages],
            charged_usd=charged,
            observed_usd=observed,
            session_spent_usd=self.spent_usd,
            session_ceiling_usd=self.session_ceiling_usd,
            identity_warning=identity_warning,
        )

    def ask_agent(self, document: Document | str | Path, question: str, *, cancel: Any = None,
                  progress: Callable[[dict[str, Any]], None] | None = None) -> AgentAnswer:
        """The optional agent mode: a bounded tool-using episode, warm-started with B1's top 4 pages.

        Each model call is checked before it is sent: against the episode cap, the per-request
        ceiling and the session's remaining budget. Its upper bound is charged before sending
        (E8's rule). If the episode stops on an API error, B1 answers instead when the budget
        allows, and the result says so.
        """
        with self._question_lock:
            return self._ask_agent(document, question, cancel=cancel, progress=progress)

    def _ask_agent(self, document: Document | str | Path, question: str, *, cancel: Any = None,
                   progress: Callable[[dict[str, Any]], None] | None = None) -> AgentAnswer:
        document = document if isinstance(document, Document) else self.open_document(document)
        question = str(question)
        if not question.strip():
            raise ValueError("the question is empty")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"the question has {len(question):,} characters; the limit is {MAX_QUESTION_CHARS:,}")
        if round(self.session_ceiling_usd - self.spent_usd, 9) <= 0:
            raise CostRefused(f"session ceiling reached (${self.spent_usd:.6f} of ${self.session_ceiling_usd:.2f}); no call made")
        texts = self.page_texts(document)
        bm25 = BM25Index(texts)
        bm25_pages = [page for page, _ in bm25.rank(question)[:B1_K]]
        retriever = self.visual_retriever(document)
        try:  # the warm start is B1's retrieval: the visual ranking, or BM25 with the reason
            ranking, retriever_name, fallback = retriever.rank(question), "visual", None
        except (OSError, RuntimeError) as error:
            ranking, retriever_name, fallback = bm25.rank(question), "bm25", f"{type(error).__name__}: {error}"
        warm = [page for page, _ in ranking[:B1_K]]
        environment = AppAgentDocument(self, document, retriever)
        spent_before = self.spent_usd
        self._question = question

        def spend_guard(upper: float) -> None:
            if not self.live:
                return
            with self._spend_lock:
                remaining = round(self.session_ceiling_usd - self.spent_usd, 9)
                if upper > self.per_request_ceiling_usd or upper > remaining:
                    raise BudgetRefused(f"the next call could cost ${upper:.6f}: above the per-request ceiling "
                                        f"${self.per_request_ceiling_usd:.6f} or the session's remaining ${remaining:.6f}")
                self.spent_usd = round(self.spent_usd + upper, 9)
            self._log({"record": "attempt", "mode": "live", "workflow": "agent", "question": question,
                       "cost_upper_usd": round(upper, 9), "charged_usd": round(upper, 9),
                       "session_spent_usd": self.spent_usd})

        def on_call(record: dict[str, Any]) -> None:
            self._log({"record": "agent_call", "mode": self.mode, "question": question, **record})
            if progress is not None:  # v1.1.0: provisional progress for the page (never the answer)
                try:
                    progress(dict(record))
                except Exception:  # a display problem must not stop the episode
                    pass

        create = self.create if self.live else OfflineAgentReader(texts)
        remaining = round(self.session_ceiling_usd - self.spent_usd, 9) if self.live else None
        result = run_agent(question, environment, create, warm_pages=warm, retriever=retriever_name,
                           retrieval_fallback_reason=fallback, limits=self.agent_limits, max_usd=remaining,
                           spend_guard=spend_guard, on_call=on_call, cancel=cancel, context_note=self.fiscal_note(document),
                           create_with_timeout=(lambda seconds: with_timeout(self.create, seconds)) if self.live else None)
        observed = round(result.cost_observed_usd, 9) if self.live else None
        if self.live and observed is not None:
            charged_so_far = self.spent_usd - spent_before
            if observed > charged_so_far:  # the bound was too low (it should not be): charge the difference
                self.spent_usd = round(self.spent_usd + observed - charged_so_far, 9)
        fallback_answer, fallback_error = None, None
        # B1 answers instead only after an API error: never after the deadline or a cancellation (no time is left).
        if result.aborted and result.aborted.startswith("api_error") and self.spent_usd < self.session_ceiling_usd:
            try:
                fallback_answer = self.ask(document, question)
            except Exception as error:  # e.g. the API is still down: keep the agent's trace and say why B1 failed too
                fallback_error = f"{type(error).__name__}: {str(error)[:300]}"
                self._log({"record": "agent_fallback_failed", "question": question, "error": fallback_error})
        charged = round(self.spent_usd - spent_before, 9)
        identity_warning = None
        if self.live:
            others = [model for model in result.served_models if model != LUNA_PROFILE.model]
            if others:
                identity_warning = f"replies served by {others}, not the requested {LUNA_PROFILE.model!r}"
        answer = AgentAnswer(result=result, document=document, mode=self.mode, bm25_pages=bm25_pages, charged_usd=charged,
                             observed_usd=observed, session_spent_usd=self.spent_usd,
                             session_ceiling_usd=self.session_ceiling_usd, identity_warning=identity_warning,
                             b1_fallback=fallback_answer, b1_fallback_error=fallback_error)
        self._log({"record": "agent_answer", "mode": self.mode, "charged_usd": charged, "observed_usd": observed,
                   "session_spent_usd": self.spent_usd, "document_sha256": document.sha256,
                   "identity_warning": identity_warning, **{k: v for k, v in answer.to_dict().items() if k != "fallback"},
                   "fallback_used": fallback_answer is not None})
        return answer

    def _log(self, record: dict[str, Any]) -> None:
        """Append one JSON line to the run log (append_run_log's format, plus mode and charge fields)."""
        record = {"time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), **record}
        self.run_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.run_log_path.open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")

    def _send_live(self, _timeout: float | None = None, **request):
        """Send one request to the paid API, charging its upper bound to the session first.

        Charging before sending (E8's rule) counts a call that fails or times out after it
        was sent, which may still be billed. answer_question_b1 has already refused, before
        this point, any request whose upper bound exceeds the per-request or session limit.
        """
        _, upper = check_profiled_request(request, profile=LUNA_PROFILE, max_cost_usd=self.per_request_ceiling_usd)
        self.spent_usd = round(self.spent_usd + upper, 9)
        attempt = {"mode": "live", "request_fingerprint": profiled_request_fingerprint(request), "question": self._question,
                   "cost_upper_usd": round(upper, 9), "charged_usd": round(upper, 9), "session_spent_usd": self.spent_usd}
        self._log({"record": "attempt", **attempt})  # written before sending: a failed paid call stays on record
        try:
            return (with_timeout(self.create, _timeout) if _timeout is not None else self.create)(**request)
        except Exception as error:
            self._log({"record": "attempt_failed", **attempt, "error": f"{type(error).__name__}: {error}"})
            raise

    def _identity_warning(self, result: B1Result) -> str | None:
        """gpt-6-luna is an alias: a change of served model or fingerprint is a new condition (AGENTS.md).

        Cached replies are checked too: the reply cache is keyed by the request fingerprint only
        (the served model is known only after a call), so a replayed reply may come from another
        served identity than the replies of this session.
        """
        if not self.live:
            return None
        source = "cached reply" if result.cache_hit else "reply"
        identity = (result.reply.served_model, result.reply.system_fingerprint)
        if result.reply.served_model != LUNA_PROFILE.model:
            return f"{source} served by {result.reply.served_model!r}, not the requested {LUNA_PROFILE.model!r}"
        if self.served_identity is None:
            self.served_identity = identity
        elif identity != self.served_identity:
            return f"{source} has served identity {identity}, this session started with {self.served_identity}"
        return None


# --- command line ----------------------------------------------------------------------------------------


def _summary(answer: AppAnswer) -> str:
    """A short human-readable report of one answer."""
    result = answer.result
    lines = []
    if answer.offline:
        lines.append("*** OFFLINE PLACEHOLDER: no model was called; the answer below is not a result ***")
    placeholder = "  [computed on a placeholder reply]" if answer.offline else ""
    answer_text = result.reply.answer if result.reply.error is None else f"(reply error: {result.reply.error})"
    lines += [
        f"Document : {answer.document.name} ({answer.document.page_count} pages, sha256 {answer.document.sha256[:12]})",
        f"Answer   : {json.dumps(answer_text, ensure_ascii=False) if not isinstance(answer_text, str) else answer_text}",
        f"Cited    : {result.reply.cited_pages}   citations ok: {result.citations.ok}{placeholder}",
        f"Retriever: {result.retriever}" + (f" (fallback: {result.fallback_reason})" if result.fallback_reason else ""),
        f"Pages    : supplied {result.supplied_pages}; BM25 top-{len(answer.bm25_pages)} {answer.bm25_pages}",
    ]
    for (page, score), item in zip(result.grounding.quote_scores, result.reply.evidence):
        flag = "found on page" if score >= result.grounding.threshold else "NOT found on page"
        lines.append(f"Quote p.{page}: {item.quote!r} -> {flag} (match {score:.2f})")
    lines += [
        "Grounding: " + ("quotes supported" if result.grounding.quotes_supported else "quotes NOT all supported")
        + f"; numeric support: {result.grounding.numeric_support}  (trust signal, not a correctness check){placeholder}",
        f"Cost     : <= {result.estimated_prompt_tokens:,} prompt + {LUNA_PROFILE.max_output_tokens} output tokens, "
        f"<= ${result.cost_upper_usd:.6f}; charged ${answer.charged_usd:.6f}; session ${answer.session_spent_usd:.6f} "
        f"of ${answer.session_ceiling_usd:.2f}" + ("; cache hit" if result.cache_hit else ""),
    ]
    if answer.identity_warning:
        lines.append(f"WARNING  : {answer.identity_warning}")
    return "\n".join(lines)


def _agent_summary(answer: AgentAnswer) -> str:
    """A short human-readable report of one agent episode, with its trace."""
    result = answer.result
    lines = []
    if answer.offline:
        lines.append("*** OFFLINE PLACEHOLDER: no model was called; the answer below is not a result ***")
    shown = result.answer if result.error is None else f"(no valid answer: {result.error})"
    lines += [
        f"Document : {answer.document.name} ({answer.document.page_count} pages, sha256 {answer.document.sha256[:12]})",
        f"Mode     : agent ({result.prompt_version}); warm start {result.warm_pages} from {result.retriever}"
        + (f" (fallback: {result.retrieval_fallback_reason})" if result.retrieval_fallback_reason else ""),
        f"Answer   : {shown if isinstance(shown, str) else json.dumps(shown, ensure_ascii=False)}",
        f"Cited    : {result.cited_pages}; pages seen {result.pages_seen}",
    ]
    for item in result.evidence:
        lines.append(f"Quote p.{item['page']}: {item['quote']!r}")
    if result.calculation_id:
        calc = result.calculations[result.calculation_id]
        lines.append(f"Formula  : {calc['formula']} = {calc['result']} {calc['unit'] or ''} ({calc['substituted']})")
    for step in result.steps:
        lines.append(f"  step {step.call}: {step.action} {json.dumps(step.inputs.get('arguments', ''), default=str)[:120]}")
    for warning in result.warnings:
        lines.append(f"WARNING  : {warning}")
    lines.append(f"Cost     : charged ${answer.charged_usd:.6f}; session ${answer.session_spent_usd:.6f} of "
                 f"${answer.session_ceiling_usd:.2f}; {result.calls} calls, {result.latency_s:.1f} s")
    if answer.b1_fallback is not None:
        lines += ["--- the agent stopped on an API error; B1's answer follows ---", _summary(answer.b1_fallback)]
    return "\n".join(lines)


def _app_from_args(args) -> B1App:
    encoder = None
    if getattr(args, "load_encoder", False):
        # Checks the checkpoint with os.stat only; the model itself is loaded on first use.
        encoder = ColQwen2Encoder(work_dir=Path(args.data_dir) / "encoder_work", device=getattr(args, "device", "auto"),
                                  condition=getattr(args, "encoder_condition", "e5"))
    return B1App(data_dir=args.data_dir, live=getattr(args, "live", False), encoder=encoder,
                 per_request_ceiling_usd=args.max_request_usd, session_ceiling_usd=args.session_ceiling_usd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m visualdoc.app", description="VisualDoc B1: cited answers about a PDF.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="caches, uploads and logs (default %(default)s)")
    parser.add_argument("--max-request-usd", type=float, default=PER_REQUEST_CEILING_USD, help="per-request ceiling (default %(default)s)")
    parser.add_argument("--session-ceiling-usd", type=float, default=SESSION_CEILING_USD, help="session ceiling (default %(default)s)")
    commands = parser.add_subparsers(dest="command", required=True)

    ask = commands.add_parser("ask", help="answer one question about one PDF")
    ask.add_argument("pdf", type=Path)
    ask.add_argument("question")
    ask.add_argument("--k", type=int, default=B1_K, help="pages read by the model (default %(default)s, as in B1)")
    ask.add_argument("--live", action="store_true", help="call gpt-6-luna (paid; needs OPENAI_API_KEY exported)")
    ask.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"],
                       help="encoder device (auto: Apple MPS on an M-series Mac, else the CPU)")
    ask.add_argument("--encoder-condition", default="e5", choices=["e5", "cuda-torch2.14"],
                       help="e5 (validated, default) or cuda-torch2.14 (Datalab A100: a declared new condition)")
    ask.add_argument("--load-encoder", action="store_true", help="allow loading ColQwen2 (4.4 GB) to encode a new question")
    ask.add_argument("--json", action="store_true", help="print the full result as JSON")
    ask.add_argument("--agent", action="store_true", help="optional agent mode (bounded tools; B1 is the default)")

    index = commands.add_parser("index", help="build the visual index of a PDF")
    index.add_argument("pdf", type=Path)
    index.add_argument("--from-e5-cache", type=Path, nargs="?", const=DEFAULT_E5_CACHE, default=None,
                       help="import notebook 04's embeddings (development documents; default %(const)s)")
    index.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"],
                       help="encoder device (auto: Apple MPS on an M-series Mac, else the CPU)")
    index.add_argument("--encoder-condition", default="e5", choices=["e5", "cuda-torch2.14"],
                       help="e5 (validated, default) or cuda-torch2.14 (Datalab A100: a declared new condition)")
    index.add_argument("--load-encoder", action="store_true", help="encode with ColQwen2 (loads 4.4 GB; ~13 s per page on an M1)")

    serve = commands.add_parser("serve", help="start the local web UI on 127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--live", action="store_true", help="call gpt-6-luna (paid; needs OPENAI_API_KEY exported)")
    serve.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"],
                       help="encoder device (auto: Apple MPS on an M-series Mac, else the CPU)")
    serve.add_argument("--encoder-condition", default="e5", choices=["e5", "cuda-torch2.14"],
                       help="e5 (validated, default) or cuda-torch2.14 (Datalab A100: a declared new condition)")
    serve.add_argument("--load-encoder", action="store_true", help="allow loading ColQwen2 (4.4 GB) to encode new questions")

    args = parser.parse_args(argv)
    try:
        app = _app_from_args(args)
        if args.command == "ask" and args.agent:
            answer = app.ask_agent(args.pdf, args.question)
            print(json.dumps(answer.to_dict(), indent=2, default=str) if args.json else _agent_summary(answer))
            if answer.offline:
                print("Offline mode: the episode used a placeholder reader, not a model.", file=sys.stderr)
        elif args.command == "ask":
            answer = app.ask(args.pdf, args.question, k=args.k)
            print(json.dumps(answer.to_dict(), indent=2, default=str) if args.json else _summary(answer))
            if answer.offline:
                print("Offline mode: the answer is a placeholder from OfflineB1Reader, not a model result.", file=sys.stderr)
        elif args.command == "index":
            document = app.open_document(args.pdf)
            started = time.perf_counter()

            def progress(stage: str, done: int, total: int) -> None:
                print(f"\r{stage}: {done}/{total} pages ({time.perf_counter() - started:.0f} s)", end="", file=sys.stderr,
                      flush=True)

            key = app.build_visual_index(document, e5_cache_dir=args.from_e5_cache, progress=progress)
            print(file=sys.stderr)
            print(f"Visual index for {document.name}: {app.store.path(key)}")
        else:
            from .web import serve_forever

            serve_forever(app, port=args.port)
    except (ValueError, RuntimeError, PermissionError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
