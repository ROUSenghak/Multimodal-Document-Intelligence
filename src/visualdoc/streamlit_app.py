"""VisualDoc AI: a Streamlit front end over ``B1App`` (demo UI; the measured modules are untouched).

Run (from the repository root, in the GPU environment):

    scripts/run_demo.sh                   # offline: retrieval runs, answers are labelled placeholders
    VISUALDOC_LIVE=1 scripts/run_demo.sh  # live: paid calls to the reader, under the spend ceiling

Settings come from the environment, read once when the server starts:
- VISUALDOC_LIVE=1                     live answers (needs OPENAI_API_KEY; paid)
- VISUALDOC_DEMO_DATA_DIR              caches, uploads, indexes and logs (default data/cache/demo, git-ignored)
- VISUALDOC_SESSION_CEILING_USD        spend ceiling of the server process on the charged upper bound (default 1.00)
- VISUALDOC_DEVICE                     encoder device: cuda (default when available), mps (default on Apple
                                       silicon), cpu, or off (keyword search only). Without torch or the local
                                       ColQwen2 checkpoint the encoder is off.
- VISUALDOC_ENCODER_CONDITION          cuda-torch2.14 on the GPU (default there), e5 otherwise

Layout: the sidebar manages the document (sample or upload, index status, answering mode); the
centre holds one conversation per document; the right column is a page viewer driven by the
citations. Research mode adds retrieval scores, traces, checks, costs and a B1-vs-agent comparison.

Every answer comes from B1App's public methods (open_document, save_upload, visual_retriever,
has_visual_index, start_index_job, ask, ask_agent, page_texts, zoom_png); every guard is the
application's own. This file only adds presentation, and two things the application leaves to its
caller: questions are serialised across browser sessions (one lock), and each document is opened
once per server instead of on every rerun. The viewer renders pages from the PDF itself and draws a
highlight only where PyMuPDF finds a quote that the grounding check matched on that page.

The backend answers each question independently: neither B1 nor the agent receives the earlier
turns. The conversation is a per-document history, and the page says so.
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import pymupdf
import streamlit as st
from PIL import Image, ImageDraw

from visualdoc.answering import LUNA_PROFILE, NOT_ANSWERABLE
from visualdoc.agent import AgentLimits
from visualdoc.app import (B1_DEADLINE_S, MAX_QUESTION_CHARS, REPO_ROOT, AgentAnswer, AppAnswer, B1App, Cancelled,
                           CostRefused, DeadlineExceeded, Document, PoolDocumentRefused, UnavailableRetriever)
from visualdoc.retrieval import BM25Index

SAMPLES_DIR = REPO_ROOT / "data" / "external" / "independent_filings" / "pdfs"
# Independent public filings (v1.1.0): companies outside FinanceBench, TAT-DQA and MMLongBench-Doc, and outside the
# acceptance set (data/external/independent_filings/manifest.json gives URLs and SHA-256). The suggested questions are
# demonstrations, not evaluation items. With another data dir or encoder condition, the sidebar shows keyword search.
SAMPLES: dict[str, list[str]] = {
    "starbucks_fy2024_ar": ["What were Starbucks' total net revenues in fiscal 2024?",
                            "How many stores did Starbucks operate at the end of fiscal 2024?"],
    "tractorsupply_2024_ar": ["What were Tractor Supply's net sales in fiscal 2024?",
                              "How many Tractor Supply stores were open at the end of fiscal 2024?"],
    "mattel_2024_q4_release": ["What were Mattel's net sales for the full year 2024?",
                               "By how much did Mattel's full-year 2024 net sales change compared with 2023?"],
}
WORKFLOWS = {"b1": "Direct (B1)", "agent": "Agent (experimental)"}
WORKFLOW_HELP = ["One reading of the 4 best-ranked pages: the validated baseline",
                 "Searches, reads more pages, zooms and calculates; up to 8 model calls"]
ZOOMS = {"Fit": 1.0, "150%": 1.5, "200%": 2.0, "300%": 3.0}
VIEW_WIDTH_PX = 1000  # rendered width of a whole page at "Fit"
MAX_TURNS = 20  # per document; older turns are dropped (agent turns hold zoom images)
CSS = """<style>
.block-container {padding-top: 2.2rem; padding-bottom: 1rem;}
[data-testid="stSidebarHeader"] {height: 2.5rem;}
[data-testid="stChatMessage"] {padding: .35rem .5rem;}
blockquote {margin: .25rem 0 .25rem 0; font-size: .92rem;}
.st-key-chat_pane {height: calc(100vh - 13rem) !important; min-height: 360px;}
.st-key-page_pane, .st-key-page_pane_zoom {background: rgba(128, 128, 128, .08);}
.st-key-page_pane {height: calc(100vh - 13rem) !important; min-height: 360px;}
.st-key-page_pane_zoom {height: calc(100vh - 18rem) !important; min-height: 300px;}
.st-key-view_page [data-testid="stNumberInputStepDown"], .st-key-view_page [data-testid="stNumberInputStepUp"] {display: none;}
</style>"""
AVATARS = {"user": ":material/person:", "assistant": ":material/description:"}


# --- application, locks and caches (shared by every browser session of this server) -------------------


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@st.cache_resource(show_spinner="Starting VisualDoc AI…")
def get_app() -> B1App:
    """One application, and so one spend ledger, for the whole server process."""
    data_dir = Path(os.environ.get("VISUALDOC_DEMO_DATA_DIR") or REPO_ROOT / "data" / "cache" / "demo")
    return B1App(data_dir=data_dir, live=os.environ.get("VISUALDOC_LIVE") == "1", encoder=make_encoder(data_dir),
                 session_ceiling_usd=_env_float("VISUALDOC_SESSION_CEILING_USD", 1.00))


def make_encoder(data_dir: Path) -> Any | None:
    """The ColQwen2 encoder, or None (keyword search only) when it is off, its checkpoint is absent or torch is missing.

    Nothing is downloaded: the checkpoint must already be in data/cache/hf/ (docs/local_mac.md). Only the files'
    sizes are checked here; the 4.4 GB model loads on the first new question or index job.
    """
    from visualdoc.visual_index import ColQwen2Encoder, default_device, weights_problem

    device = os.environ.get("VISUALDOC_DEVICE", "")
    reason = "VISUALDOC_DEVICE=off" if device == "off" else weights_problem()
    if reason is None:
        try:
            import torch
        except ImportError as error:  # the light install (no visual extra)
            reason = f"torch is not installed ({error})"
    if reason:
        print(f"VisualDoc: visual retrieval off, keyword search only: {reason}", file=sys.stderr)
        return None
    device = device or ("cuda" if torch.cuda.is_available() else default_device())  # mps on Apple silicon
    condition = os.environ.get("VISUALDOC_ENCODER_CONDITION") or ("cuda-torch2.14" if device.startswith("cuda") else "e5")
    return ColQwen2Encoder(work_dir=data_dir / "encoder_work", device=device, condition=condition)


def ask_lock(app: B1App) -> threading.Lock:
    """Questions run one at a time: B1App's spend ledger and attempt records are not safe under concurrent asks.

    The lock lives on the app, which every browser session of the server shares (dict.setdefault is atomic).
    """
    return app.__dict__.setdefault("_demo_ask_lock", threading.Lock())


@st.cache_resource
def document_cache() -> dict[tuple, Document]:
    """Opened documents by (app, path, mtime): opening hashes and profiles the PDF, about 4 s for a 10-K."""
    return {}


def current_app() -> B1App:
    """The server's app; tests put their own (offline, fake encoder) in session state before the first run."""
    return st.session_state.get("_app_override") or get_app()


def available_samples() -> dict[str, tuple[Path, list[str]]]:
    override = st.session_state.get("_samples_override")
    if override is not None:
        return override
    return {name: (SAMPLES_DIR / f"{name}.pdf", questions) for name, questions in SAMPLES.items()
            if (SAMPLES_DIR / f"{name}.pdf").is_file()}


# --- small helpers ---------------------------------------------------------------------------------


def md(text: Any) -> str:
    """Model or user text as literal markdown: `$` would start LaTeX, `*`/`_`/`#` would format."""
    return re.sub(r"([\\`*_{}\[\]<>()#+!|$~])", r"\\\1", str(text))


def md_amounts(text: str) -> str:
    """Escape every `$` not already escaped: for messages that mix application text with usd() amounts."""
    return re.sub(r"(?<!\\)\$", r"\\$", text)


def answer_text(answer: Any) -> str:
    return "; ".join(str(item) for item in answer) if isinstance(answer, list) else str(answer)


def friendly_error(error: BaseException, app: B1App | None = None, filename: str | None = None) -> str:
    """The error's message without server paths or content-hash file names."""
    text = str(error) or type(error).__name__
    for root in filter(None, [str(app.data_dir) if app else None, str(REPO_ROOT)]):
        text = text.replace(root + os.sep, "").replace(root, "")
    return re.sub(r"'?[^\s']*[0-9a-f]{64}\.pdf'?", filename or "the uploaded file", text)


def plain_reason(reason: str | None, app: B1App | None = None) -> str:
    """Why visual retrieval did not run, without the CLI advice the application's reasons carry."""
    text = friendly_error(RuntimeError(reason or "unknown reason"), app)
    if "no visual index for this PDF" in text:
        return "no visual index yet"
    condition = re.search(r"built under encoder condition '([^']+)', this app runs '([^']+)'", text)
    if condition:
        return (f"the visual index was built with encoder setting {condition[1]}, but this server runs "
                f"{condition[2]}; rebuild it here or start the server with the GPU encoder")
    if "busy building a visual index" in text:
        return "the encoder is busy building a visual index; ask again when it has finished"
    if "embedding" in text and ("encoder is off" in text or "no encoder" in text):
        return "this question has no cached query embedding and the encoder is not loaded"
    return text


def document_kind(document: Document) -> str:
    scanned = len(document.ocr_pages)
    if scanned == 0:
        return "digital text"
    if scanned == document.page_count:
        return "scanned (OCR text)"
    return f"{scanned} page{'s' if scanned > 1 else ''} without a text layer (OCR)"


def page_ref(app: B1App, document: Document, page: int) -> str:
    """'p. 54', or 'p. 54 (printed 51)' when the PDF defines page labels. Pages are 1-based PDF indices."""
    if not 1 <= page <= document.page_count:  # a model can cite any number: never index the PDF with it
        return f"p. {page} (not in this document)"
    try:
        label = page_label(ViewerLock(app._pdf_lock), str(document.path), document.sha256, page)
    except PdfBusy:  # a long PDF read elsewhere: the printed label can wait
        label = ""
    return f"p. {page}" + (f" (printed {label})" if label and label != str(page) else "")


def fmt(value: Any, usd_amount: bool = False) -> str:
    """A table cell for research mode: lists joined, booleans as yes/no, nothing as '–' (no Python reprs)."""
    if value is None or value == [] or value == ():
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (list, tuple)):
        return ", ".join(map(str, value))
    if usd_amount and isinstance(value, (int, float)):
        return f"${value:.6f}"
    return str(value)


def usd(value: float | None, digits: int = 4) -> str:
    """A dollar amount for markdown text: the escaped `\\$` keeps two amounts from being typeset as LaTeX."""
    return "–" if value is None else "\\$" + f"{value:.{digits if value >= 0.01 or value == 0 else 4}f}"


# --- PDF rendering for the viewer (PyMuPDF is not thread-safe: always under the app's PDF lock) --------

PDF_WAIT_S = 2.0  # longest wait for the PDF lock before the viewer shows a placeholder instead


class PdfBusy(RuntimeError):
    """The app's PDF lock stayed held (an index build rendering pages, or OCR of a scanned document)."""


class ViewerLock:
    """The app's PDF lock for the page's own reads, given up after PDF_WAIT_S so that the page never hangs.

    Since v1.0.1 a question holds the PDF lock only while PyMuPDF runs (a few renders), not during the model
    call, so the viewer renders while another session's question is answered.
    """

    def __init__(self, lock: Any):
        self.lock = lock

    def __enter__(self) -> None:
        if not self.lock.acquire(timeout=PDF_WAIT_S):
            raise PdfBusy("the PDF is being read by another task")

    def __exit__(self, *exc: Any) -> None:
        self.lock.release()



@st.cache_data(max_entries=512, show_spinner=False)
def page_label(_lock: Any, path: str, sha: str, page: int) -> str:
    with _lock, pymupdf.open(path) as pdf:
        return pdf[page - 1].get_label() or ""


@st.cache_data(max_entries=256, show_spinner=False)
def quote_rects(_lock: Any, path: str, sha: str, page: int, quotes: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
    """Where the quotes occur on the page, in the displayed (rotated) page's points; () when none is located."""
    rects: list[tuple[float, ...]] = []
    with _lock, pymupdf.open(path) as pdf:
        pdf_page = pdf[page - 1]
        for quote in quotes:
            quote = " ".join(quote.split())
            if len(quote) < 6:  # too short to locate without matching unrelated text
                continue
            for rect in pdf_page.search_for(quote):
                shown = rect * pdf_page.rotation_matrix
                rects.append((shown.x0, shown.y0, shown.x1, shown.y1))
    return tuple(rects)


@st.cache_data(max_entries=48, show_spinner=False)
def render_view(_lock: Any, path: str, sha: str, page: int, zoom: float, cx: float, cy: float,
                rects: tuple[tuple[float, ...], ...]) -> bytes:
    """The page at VIEW_WIDTH_PX × zoom, highlights drawn, cropped to a window of the 'Fit' size around (cx, cy)."""
    with _lock, pymupdf.open(path) as pdf:
        pdf_page = pdf[page - 1]
        scale = VIEW_WIDTH_PX * zoom / pdf_page.rect.width
        pixmap = pdf_page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    if rects:
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        pad = 2 * zoom
        for x0, y0, x1, y1 in rects:
            draw.rectangle([x0 * scale - pad, y0 * scale - pad, x1 * scale + pad, y1 * scale + pad],
                           fill=(255, 196, 0, 70), outline=(214, 140, 0, 255), width=max(2, round(zoom)))
        image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    if zoom > 1:
        width, height = image.size
        window_w, window_h = width / zoom, height / zoom
        left = min(max(cx * width - window_w / 2, 0), width - window_w)
        top = min(max(cy * height - window_h / 2, 0), height - window_h)
        image = image.crop((round(left), round(top), round(left + window_w), round(top + window_h)))
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


@st.cache_data(max_entries=64, show_spinner=False)
def page_size(_lock: Any, path: str, sha: str, page: int) -> tuple[float, float]:
    with _lock, pymupdf.open(path) as pdf:
        rect = pdf[page - 1].rect
        return rect.width, rect.height


# --- one answer, normalised for display -------------------------------------------------------------


def view_of(answer: AppAnswer | AgentAnswer) -> dict[str, Any]:
    """The fields the conversation shows, for a B1 answer or an agent episode."""
    if isinstance(answer, AppAnswer):
        r, reply = answer.result, answer.result.reply
        evidence = [(item.page, item.quote) for item in reply.evidence]
        scores = [score for _, score in r.grounding.quote_scores]
        v = dict(workflow="b1", text=answer_text(reply.answer), error=reply.error, cited=list(reply.cited_pages),
                 threshold=r.grounding.threshold, numeric_support=r.grounding.numeric_support,
                 citations_ok=r.citations.ok, invalid=list(r.citations.invalid), pages_read=list(r.supplied_pages),
                 retriever=r.retriever, fallback_reason=r.fallback_reason, calculation=None, warnings=[],
                 calls=0 if answer.offline or r.cache_hit else 1, cache_hit=r.cache_hit)
        if any(page in answer.document.ocr_pages for page in reply.cited_pages):
            v["warnings"].append("a cited page is scanned: its text comes from OCR and may contain errors")
    else:
        r = answer.result
        evidence = [(item["page"], item["quote"]) for item in r.evidence]
        scores = [score for _, score in r.grounding.get("quote_scores", [])]
        v = dict(workflow="agent", text=answer_text(r.answer), error=r.error, cited=list(r.cited_pages),
                 threshold=r.grounding.get("threshold", 0.9), numeric_support=r.grounding.get("numeric_support"),
                 citations_ok=bool(r.citations.get("ok")), invalid=list(r.citations.get("invalid", [])),
                 pages_read=list(r.pages_seen), retriever=r.retriever, fallback_reason=r.retrieval_fallback_reason,
                 calculation=r.calculations.get(r.calculation_id) if r.calculation_id else None,
                 warnings=list(r.warnings), calls=0 if answer.offline else r.calls, cache_hit=False)
    v["evidence"] = [(page, quote, scores[i] if i < len(scores) else None) for i, (page, quote) in enumerate(evidence)]
    v["offline"] = answer.offline
    if answer.offline:
        v["state"] = "placeholder"
    elif v["error"]:
        v["state"] = "error"
    elif v["text"] == NOT_ANSWERABLE:
        v["state"] = "abstain"
    else:
        v["state"] = "answer"
    return v


def located_quotes(v: dict[str, Any], document: Document) -> dict[int, list[str]]:
    """Quotes worth highlighting: the grounding check matched them on a page with a native text layer."""
    if v["state"] == "placeholder":
        return {}
    marks: dict[int, list[str]] = {}
    for page, quote, score in v["evidence"]:
        if score is not None and score >= v["threshold"] and page not in document.ocr_pages:
            marks.setdefault(page, []).append(quote)
    return marks


def calc_value(calc: dict[str, Any]) -> str:
    unit = calc.get("unit") or ""
    scale = calc.get("scale")
    if unit == "ratio" and re.search(r"\*\s*100\s*$", calc.get("formula") or ""):
        return f"{calc['result']} % (a ratio × 100)"  # the calculator types any quotient as a ratio
    return f"{calc['result']} {unit}" + (f" ({scale})" if scale and scale != "units" else "")


def step_summary(step: Any) -> str:
    args = step.inputs.get("arguments") or {}
    out = step.output or {}
    action = step.action
    if action == "search_pages":
        return f"Searched “{args.get('query', '')}”"
    if action == "read_pages":
        return "Read pages " + ", ".join(map(str, args.get("pages", [])))
    if action == "extract_text":
        return f"Extracted the text of p. {args.get('page')}"
    if action == "zoom_region":
        return f"Zoomed into p. {args.get('page')}"
    if action == "calculate":
        return f"Calculated {args.get('metric') or args.get('expression') or ''}".strip()
    if action == "finish":
        return "Finished" + (f" (rejected: {out['error']})" if out.get("error") else "")
    if action == "api_error":
        return f"API error: {str(out.get('error', ''))[:160]}"
    return action.replace("_", " ").capitalize() + (f": {str(out.get('error'))[:160]}" if out.get("error") else "")


# --- asking --------------------------------------------------------------------------------------------


def rankings(app: B1App, document: Document, question: str) -> dict[str, Any]:
    """Top-10 visual and BM25 rankings with scores, recomputed for research mode (the query embedding is cached)."""
    out: dict[str, Any] = {"bm25": BM25Index(app.page_texts(document)).rank(question)[:10]}
    try:
        retriever = app.visual_retriever(document)
        out["visual"] = [(page, float(score)) for page, score in retriever.rank(question)[:10]]
    except Exception as error:  # no index, other encoder condition, encoder busy: the reason is the result
        out["visual_error"] = friendly_error(error, app)
    return out


def run_question(app: B1App, document: Document, question: str, workflow: str,
                 thread: list[dict[str, Any]] | None = None, *, cancel: threading.Event | None = None,
                 progress: Any = None) -> dict[str, Any]:
    """Ask once and keep everything the conversation shows; an exception becomes the turn's error.

    With ``thread``, the turn is stored, and the viewer focused, before this returns: a click during a
    long call makes Streamlit rerun at the caller's next ``st`` call, which must not lose a paid answer.
    Without it no ``st`` call is made, so a worker thread may run it (``start_job``).
    """
    turn: dict[str, Any] = {"id": uuid.uuid4().hex[:10], "question": question, "workflow": workflow,
                            "answer": None, "error": None, "elapsed": 0.0, "charged": 0.0, "ranking": None,
                            "compare": None}
    with ask_lock(app):
        spent = app.spent_usd
        started = time.perf_counter()
        try:
            turn["answer"] = (app.ask_agent(document, question, cancel=cancel, progress=progress) if workflow == "agent"
                              else app.ask(document, question, cancel=cancel))
        except Cancelled:
            turn["error"] = "Stopped by you before the model call: nothing was sent."
        except DeadlineExceeded as error:
            turn["error"] = f"No answer: {friendly_error(error, app)}."
        except CostRefused as error:
            message = friendly_error(error, app)
            turn["error"] = (message[:1].upper() + message[1:] if message.lower().startswith("refused")
                             else f"Refused before any model call: {message}")
        except (ValueError, PermissionError) as error:
            turn["error"] = friendly_error(error, app)
        except Exception as error:  # an API or network failure (openai errors are plain Exceptions)
            message = str(error) and friendly_error(error, app)[:400]
            if "timeout" in type(error).__name__.lower() and time.perf_counter() - started >= B1_DEADLINE_S - 1:
                turn["error"] = f"No answer within the {B1_DEADLINE_S:.0f} s time limit: the model call timed out."
            else:
                turn["error"] = f"The model call failed ({message or type(error).__name__})."
        turn["elapsed"] = time.perf_counter() - started
        turn["charged"] = round(app.spent_usd - spent, 9)
        if turn["error"] and turn["charged"] > 0:
            turn["error"] += f" Its cost upper bound ({usd(turn['charged'])}) stays charged: a failed call may still be billed."
        if turn["answer"] is not None:
            turn["ranking"] = rankings(app, document, question)
    if thread is not None:
        thread.append(turn)
        del thread[:-MAX_TURNS]
        focus_turn(document, turn)
    return turn


def start_job(app: B1App, document: Document, question: str, workflow: str) -> dict[str, Any]:
    """Answer in a worker thread, so the page can show progress and a Stop button meanwhile (v1.1.0)."""
    job: dict[str, Any] = {"id": uuid.uuid4().hex[:10], "sha": document.sha256, "name": document.name,
                           "question": question, "workflow": workflow, "cancel": threading.Event(), "steps": [],
                           "turn": None, "started": time.perf_counter()}

    def work() -> None:
        job["turn"] = run_question(app, document, question, workflow, cancel=job["cancel"], progress=job["steps"].append)

    job["thread"] = threading.Thread(target=work, name=f"question-{job['id']}", daemon=True)
    job["thread"].start()
    st.session_state.job = job
    return job


def finish_job(document: Document | None) -> bool:
    """Store a finished job's turn in its document's conversation; True if one was stored."""
    ss = st.session_state
    job = ss.get("job")
    if job is None or job["thread"].is_alive():
        return False
    ss.pop("job")
    if job["turn"] is not None:
        thread = ss.threads.setdefault(job["sha"], [])
        thread.append(job["turn"])
        del thread[:-MAX_TURNS]
        if document is not None and document.sha256 == job["sha"]:
            focus_turn(document, job["turn"])
    return True


STEP_LABELS = {"search_pages": "searched the document", "read_pages": "read pages", "extract_text": "read a page's text",
               "zoom_region": "zoomed into a region", "calculate": "asked the calculator", "finish": "wrote the answer",
               "finish_rejected": "answer rejected by a check, revising", "protocol_error": "reply incomplete, retrying",
               "api_error": "model call failed", "timeout": "model call timed out"}


def progress_text(job: dict[str, Any]) -> str:
    """Provisional progress only: what has happened so far, never a partial answer."""
    elapsed = time.perf_counter() - job["started"]
    if job["workflow"] == "agent":
        limit = AgentLimits().max_seconds
        lines = [f"**Agent working** · {elapsed:.0f} s of at most {limit:.0f} s · provisional steps, not an answer"]
        for record in job["steps"]:
            action = record.get("action") or record.get("status") or "model call"
            lines.append(f"{record.get('call', '?')}. {STEP_LABELS.get(action, action.replace('_', ' '))}")
    else:
        lines = [f"**Reading the 4 best-ranked pages** · {elapsed:.0f} s of at most {B1_DEADLINE_S:.0f} s"]
    if job["cancel"].is_set():
        lines.append("Stopping: a model call already sent cannot be recalled, so this ends when it returns.")
    return "  \n".join(lines)


def job_panel(document: Document) -> None:
    """The running question: progress until it ends, a Stop button, then the page reruns with the answer."""
    ss = st.session_state
    job = ss.job
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(md(job["question"]))
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        if st.button("Stop", key=f"stop-{job['id']}", icon=":material/stop_circle:", disabled=job["cancel"].is_set()):
            job["cancel"].set()
        area = st.empty()
        while job["thread"].is_alive():  # a click elsewhere reruns the page here; the job keeps running
            area.markdown(progress_text(job))
            time.sleep(0.25)
    finish_job(document)
    ss.scroll_chat = True
    st.rerun()


def focus_viewer(document: Document, page: int, marks: dict[int, list[str]]) -> None:
    """Show a page in the viewer, with the quotes to highlight; the viewer centres a zoom on the first one."""
    ss = st.session_state
    ss.view_sha, ss.view_page, ss.view_marks, ss.view_recentre = document.sha256, int(page), marks, True
    if not marks.get(page):
        ss.view_zoom = "Fit"


def showing(document: Document, page: int) -> bool:
    ss = st.session_state
    return ss.get("view_sha") == document.sha256 and ss.get("view_page") == page


def focus_turn(document: Document, turn: dict[str, Any]) -> None:
    if turn["answer"] is None:
        return
    v = view_of(turn["answer"])
    pages = [p for p in (v["cited"] or v["pages_read"]) if 1 <= p <= document.page_count]
    if pages:
        focus_viewer(document, pages[0], located_quotes(v, document))


# --- sidebar: document, index, mode -----------------------------------------------------------------


def sidebar(app: B1App, samples: dict[str, tuple[Path, list[str]]]) -> Document | None:
    ss = st.session_state
    with st.sidebar:
        st.markdown("#### VisualDoc AI")
        st.caption("Cited answers from financial filings")
        source = st.radio("Source", ["Sample filing", "Upload a PDF"], horizontal=True, key="source",
                          label_visibility="collapsed")
        document = None
        if source == "Sample filing":
            if not samples:
                st.info("No sample filing on disk: upload a PDF.")
            else:
                name = st.selectbox("Filing", list(samples), key="sample", format_func=lambda n: n.replace("_", " "))
                path = samples[name][0]
                key = (id(app), str(path), path.stat().st_mtime_ns)
                cache = document_cache()
                try:
                    if key not in cache:
                        with st.spinner("Opening the filing…"):
                            cache[key] = app.open_document(path)
                    document = cache[key]
                    app.documents.setdefault(document.sha256, document)
                except (ValueError, PermissionError, PoolDocumentRefused, OSError) as error:
                    st.error(md(friendly_error(error, app, path.name)))
        else:
            upload = st.file_uploader(f"PDF, up to {app.max_upload_bytes // 2**20} MB and {app.max_pages} pages",
                                      type=["pdf"], key="upload")
            if upload is not None:
                uploads = ss.setdefault("uploads", {})
                if upload.file_id not in uploads:
                    try:
                        with st.spinner("Checking the PDF…"):
                            uploads[upload.file_id] = app.save_upload(upload.getvalue(), upload.name)
                    except (ValueError, PermissionError, PoolDocumentRefused, OSError) as error:
                        uploads[upload.file_id] = friendly_error(error, app, upload.name)
                if isinstance(uploads[upload.file_id], str):
                    st.error(md(uploads[upload.file_id]))
                else:
                    document = uploads[upload.file_id]
                    app.documents.setdefault(document.sha256, document)

        if document is not None:
            if source != "Sample filing":
                st.markdown(f"**{md(document.name)}**")
            st.caption(f"{document.page_count} pages · {document_kind(document)}")
            index_panel(app, document)

        st.divider()
        st.radio("Answering mode", list(WORKFLOWS), key="workflow", format_func=WORKFLOWS.get, captions=WORKFLOW_HELP)
        st.toggle("Research mode", key="research", help="Retrieval scores, tool traces, checks, model calls and costs")
        st.divider()
        if app.live:
            st.badge("Live", color="green")
            st.caption(f"Answers call {LUNA_PROFILE.model} (paid). Server spend {usd(app.spent_usd)} of "
                       f"{usd(app.session_ceiling_usd, 2)}, all browser sessions together.")
        else:
            st.badge("Offline", color="orange")
            st.caption("Retrieval runs locally. The answer model is offline.")
    return document


def retrieval_status(app: B1App, document: Document) -> tuple[str, str | None]:
    """('visual', None) when ColQwen2 page retrieval can run for this document, else ('bm25', why not)."""
    try:
        retriever = app.visual_retriever(document)
    except ValueError as error:  # an index for other bytes or page count: never used
        return "bm25", friendly_error(error, app)
    if isinstance(retriever, UnavailableRetriever):
        if not app.has_visual_index(document):
            return "bm25", "no visual index yet"
        return "bm25", plain_reason(retriever.reason, app)
    if any(job.state == "running" for job in app.index_jobs.values()):  # query encoding would find the encoder busy
        return "busy", "another document's visual index is being built; questions use keyword search until it finishes"
    return "visual", None


def index_panel(app: B1App, document: Document) -> None:
    job = app.index_jobs.get(document.sha256)
    if job is not None and job.state == "running":
        index_progress(app, document)
        return
    status, reason = retrieval_status(app, document)
    if status == "visual":
        st.caption(":green[●] Visual page index ready: ColQwen2 retrieval")
        return
    if status == "busy":
        st.caption(f":orange[●] Visual page index ready, but {reason}")
        return
    st.caption(f":orange[●] Keyword search (BM25) only: {reason}")
    if job is not None and job.state == "failed":
        st.error(f"Index build failed: {md(friendly_error(RuntimeError(job.error), app))}")
    if app.encoder is not None:
        if st.button("Build visual index", key=f"index-{document.sha256}", width="stretch"):
            try:
                app.start_index_job(document)
            except RuntimeError as error:
                st.error(md(error))
            else:
                st.rerun()


@st.fragment(run_every=2)
def index_progress(app: B1App, document: Document) -> None:
    """Refreshes only while a build runs; reruns the whole page once it has finished or failed."""
    job = app.index_jobs.get(document.sha256)
    if job is None or job.state != "running":
        st.rerun(scope="app")
    info = job.describe()
    st.progress(info["done"] / max(info["total"], 1),
                text=f"Indexing: {info['stage']} {info['done']}/{info['total']} ({info['elapsed_s']:.0f} s). "
                     "Questions use keyword search meanwhile.")


# --- conversation ------------------------------------------------------------------------------------


def conversation(app: B1App, document: Document, samples: dict[str, tuple[Path, list[str]]]) -> None:
    ss = st.session_state
    finish_job(document)  # a question that ended while this page was not polling it
    job = ss.get("job")
    thread: list[dict[str, Any]] = ss.threads.setdefault(document.sha256, [])
    box = st.container(height=560, border=False, key="chat_pane")
    question = st.chat_input("Ask a question about this document", key="chat_input", max_chars=MAX_QUESTION_CHARS,
                             disabled=job is not None)
    st.caption("Each question is answered on its own, without the earlier turns: "
               "name the company, the metric and the period.")
    question = question or ss.pop("pending", None)

    with box:
        if not thread and not question:
            suggestions = next((qs for path, qs in samples.values() if path.resolve() == document.path.resolve()), [])
            st.markdown("Ask about **" + md(document.name) + "**. Answers cite PDF pages; click a citation to "
                        "open it in the viewer.")
            for i, suggestion in enumerate(suggestions):
                st.button(suggestion, key=f"suggest-{document.sha256[:8]}-{i}", on_click=ss.__setitem__,
                          args=("pending", suggestion))
        for turn in thread:
            render_turn(app, document, turn)

        compare = ss.pop("compare_request", None)
        if compare is not None:
            turn = next((t for t in thread if t["id"] == compare), None)
            if turn is not None and turn["compare"] is None:
                other = "b1" if turn["workflow"] == "agent" else "agent"
                with st.spinner(f"Answering with {WORKFLOWS[other]} for comparison…"):
                    turn["compare"] = run_question(app, document, turn["question"], other)
                st.rerun()

        if question and job is None:
            job = start_job(app, document, question, ss.workflow)
        if job is not None and job["sha"] == document.sha256:
            job_panel(document)
        elif job is not None:
            st.caption(f"A question about {md(job['name'])} is being answered; its answer appears in that "
                       "document's conversation.")
    if ss.pop("scroll_chat", False):  # only after a new turn: a citation click must not move the conversation
        st.html("<script>setTimeout(() => {const pane = window.parent.document.querySelector('.st-key-chat_pane') "
                "|| document.querySelector('.st-key-chat_pane'); if (pane) pane.scrollTop = pane.scrollHeight;}, 300)"
                "</script>", unsafe_allow_javascript=True)


def render_turn(app: B1App, document: Document, turn: dict[str, Any]) -> None:
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(md(turn["question"]))
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        if turn["answer"] is None:
            st.error(md_amounts(turn["error"]))
            st.caption(f"{WORKFLOWS[turn['workflow']]} · {turn['elapsed']:.1f} s")
            return
        answer = turn["answer"]
        v = view_of(answer)
        render_answer(app, document, turn, v, answer)
        if isinstance(answer, AgentAnswer) and (answer.b1_fallback is not None or answer.b1_fallback_error):
            if answer.b1_fallback is not None:
                st.warning("The agent stopped on an API error. The direct reader (B1) answered instead:")
                render_answer(app, document, turn, view_of(answer.b1_fallback), answer.b1_fallback, key="fb")
            else:
                st.error(f"The agent stopped on an API error, and B1 could not answer either: {md(answer.b1_fallback_error)}")
        if st.session_state.research:
            research_panel(app, document, turn, v, answer)
        else:
            with st.expander("How this answer was found"):
                details(app, document, turn, v, answer)


def render_answer(app: B1App, document: Document, turn: dict[str, Any], v: dict[str, Any],
                  answer: AppAnswer | AgentAnswer, key: str = "") -> None:
    state = v["state"]
    marks = located_quotes(v, document)
    if state == "placeholder":
        st.info("**Offline placeholder.** The answer model is offline. These are the "
                "pages retrieved for this question.")
        pages, label = v["pages_read"], "Pages read"
    elif state == "error":
        error = str(v["error"] or "")
        if error.startswith("cancelled"):
            st.warning("Stopped by you before an answer was checked. The steps so far are in the trace.")
        elif error.startswith("deadline"):
            st.error(f"No answer within the {AgentLimits().max_seconds:.0f} s time limit. The steps so far are in the trace.")
        else:
            st.error(f"No valid answer: {md(error)}")
        pages, label = v["pages_read"], "Pages read"
    elif state == "abstain":
        st.markdown("**Not answerable** from the pages read. The document may not state it, or retrieval missed it.")
        pages, label = v["pages_read"], "Pages read"
    else:
        st.markdown(md(v["text"]))
        if v["calculation"] is not None and v["calculation"].get("status") == "ok":
            calc = v["calculation"]
            st.caption(f"Calculated: {md(calc.get('formula', ''))} = {md(calc_value(calc))}")
        pages, label = v["cited"], "Sources"

    pages = list(dict.fromkeys(pages))  # a reply may repeat a page; one button each
    if pages:
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.caption(label, width="content")
            for page in pages:
                exists = 1 <= page <= document.page_count
                unread = state != "placeholder" and page in v["invalid"]
                st.button(page_ref(app, document, page) + (" · not read by the model" if unread and exists else ""),
                          key=f"cite-{turn['id']}{key}-{page}", on_click=focus_viewer, args=(document, page, marks),
                          disabled=not exists, icon=":material/description:" if page in marks else None,
                          type="primary" if showing(document, page) else "secondary", width="content")

    if state in ("answer", "error") and v["evidence"]:
        lines = []
        for page, quote, score in v["evidence"][:4]:
            found = score is not None and score >= v["threshold"]
            status = "found on the page" if found else ":orange[not found verbatim on the page]"
            lines.append(f"> “{md(quote[:400])}”  \n> — {page_ref(app, document, page)}, {status}")
        st.markdown("\n\n".join(lines))
    for warning in v["warnings"] if state != "placeholder" else []:
        st.caption(f":orange[⚠ {md(warning)}]")
    st.caption(" · ".join(meta_line(app, turn, v, answer, fallback=bool(key))))


def meta_line(app: B1App, turn: dict[str, Any], v: dict[str, Any], answer: AppAnswer | AgentAnswer,
              fallback: bool = False) -> list[str]:
    parts = [WORKFLOWS[v["workflow"]]]
    parts.append("visual retrieval" if v["retriever"] == "visual" else "keyword search (fallback)")
    if v["workflow"] == "agent":
        parts.append(f"{v['calls']} model call{'s' if v['calls'] != 1 else ''}")
    if fallback:  # B1 answered inside the agent's turn: its time and charge are part of the agent's line
        parts.append("time and cost included above")
        return parts
    parts.append(f"{turn['elapsed']:.1f} s")
    if answer.offline:
        parts.append("no cost (offline)")
    elif v["cache_hit"]:
        parts.append("cached reply, no charge")
    else:
        parts.append(f"{usd(answer.charged_usd)} charged (upper bound)" +
                     (f", {usd(answer.observed_usd)} at list price" if answer.observed_usd is not None else ""))
    return parts


def details(app: B1App, document: Document, turn: dict[str, Any], v: dict[str, Any],
            answer: AppAnswer | AgentAnswer) -> None:
    """User mode: how the answer was found, in plain sentences."""
    if v["retriever"] == "visual":
        st.markdown("Pages were ranked by **ColQwen2 visual retrieval** over the page images.")
    else:
        st.markdown("Pages were ranked by **keyword search (BM25)**, because visual retrieval could not run: "
                    f"{md(plain_reason(v['fallback_reason'], app))}.")
    read = ", ".join(page_ref(app, document, p) for p in v["pages_read"]) or "none"
    st.markdown(f"Pages the model saw: {read}.")
    if isinstance(answer, AgentAnswer):
        r = answer.result
        st.markdown("\n".join(f"{step.call}. {md(step_summary(step))}" for step in r.steps) or "No step.")
        if r.forced_finish:
            st.caption("The last call was a forced finish (the call budget ran out).")
        for calc_id, calc in r.calculations.items():
            calculation(calc, calc_id == r.calculation_id)
    if v["state"] != "placeholder":
        st.caption("The checks confirm that the cited pages were read and that the quotes occur on them. They do not "
                   "show that the answer is correct: check the figure, its unit and its period on the page.")


def calculation(calc: dict[str, Any], chosen: bool) -> None:
    ok = calc["status"] == "ok"
    title = f"{calc['calculation_id']}: {calc.get('metric') or 'expression'}"
    title += f" = {calc_value(calc)}" + (" · used in the answer" if chosen else "") if ok else " (refused)"
    with st.container(border=True):
        st.markdown(f"**{md(title)}**")
        if calc.get("definition"):
            st.caption(md(calc["definition"]))
        if calc.get("formula"):
            st.code(calc["formula"] + (f"\n= {calc['substituted']}" if calc.get("substituted") else ""), language=None)
        operands = [{"operand": o["label"], "value": o["value"], "unit": o["unit"], "scale": o["scale"],
                     "period": o["period"], "page": o["page"], "quote": o["quote"]} for o in calc.get("operands", [])]
        if operands:
            st.dataframe(operands, hide_index=True, width="stretch")
        for reason in calc.get("reasons", []):
            st.caption(f":red[Refused: {md(reason)}]")
        failed = [check for check in calc.get("checks", []) if not check["ok"]]
        checks = calc.get("checks", [])
        st.caption(f"Checks passed: {len(checks) - len(failed)}/{len(checks)}")
        for check in failed:
            st.caption(f":red[{md(check['name'])}: {md(check['detail'])}]")
        for flag in calc.get("flags", []):
            st.caption(f":orange[⚠ {md(flag)}]")
        if ok:
            st.caption("Correct arithmetic is not a correct financial interpretation: check each operand's line item, "
                       "scale and period against its page.")


# --- research mode -------------------------------------------------------------------------------------


def research_panel(app: B1App, document: Document, turn: dict[str, Any], v: dict[str, Any],
                   answer: AppAnswer | AgentAnswer) -> None:
    names = ["Retrieval", "Trace", "Verification", "Pages & text", "Cost & model", "Compare", "Raw"]
    tabs = dict(zip(names, st.tabs(names)))
    with tabs["Retrieval"]:
        retrieval_tab(app, document, turn, v)
    with tabs["Trace"]:
        trace_tab(app, answer)
    with tabs["Verification"]:
        verification_tab(app, document, v, answer)
    with tabs["Pages & text"]:
        pages_tab(app, document, turn, v, answer)
    with tabs["Cost & model"]:
        cost_tab(turn, answer)
    with tabs["Compare"]:
        compare_tab(app, turn, v, answer)
    with tabs["Raw"]:
        st.json(answer.to_dict(), expanded=False)


def retrieval_tab(app: B1App, document: Document, turn: dict[str, Any], v: dict[str, Any]) -> None:
    ranking = turn.get("ranking") or {}
    used = set(v["pages_read"])
    st.caption(f"Primary retriever: {v['retriever']}" +
               (f" · fallback reason: {md(friendly_error(RuntimeError(v['fallback_reason']), app))}"
                if v["fallback_reason"] else ""))
    left, right = st.columns(2)
    with left:
        st.markdown("**ColQwen2 (MaxSim)**")
        if "visual" in ranking:
            st.dataframe([{"rank": i + 1, "page": p, "score": round(s, 3), "read": "✓" if p in used else ""}
                          for i, (p, s) in enumerate(ranking["visual"])], hide_index=True, width="stretch")
        else:
            st.caption(md(ranking.get("visual_error", "not computed")))
    with right:
        st.markdown("**BM25**")
        st.dataframe([{"rank": i + 1, "page": p, "score": round(float(s), 3), "read": "✓" if p in used else ""}
                      for i, (p, s) in enumerate(ranking.get("bm25", []))], hide_index=True, width="stretch")
    st.caption("Scores are recomputed for display after the answer (the query embedding is cached); "
               "the answer used the ranking recorded in its trace.")


def trace_tab(app: B1App, answer: AppAnswer | AgentAnswer) -> None:
    if isinstance(answer, AppAnswer):
        st.dataframe([{"step": s.action, "latency s": round(s.latency_s, 3), "usd bound": s.usd,
                       "output": json.dumps(s.output, default=str)[:300]} for s in answer.result.trace],
                     hide_index=True, width="stretch")
        return
    r = answer.result
    st.caption(f"Warm start: B1's top {len(r.warm_pages)} pages {r.warm_pages} · {r.calls}/{r.limits.max_calls} reader steps · "
               f"{r.searches} searches" + (" · forced finish" if r.forced_finish else "") +
               (f" · stopped: {md(r.aborted)}" if r.aborted else ""))
    for step in r.steps:
        with st.expander(f"{step.call}. {step.action} · {step.latency_s:.1f} s · bound {usd(step.usd_upper)}"):
            st.caption(md(step_summary(step)))
            st.json(step.inputs, expanded=False)
            message = step.output.get("message") or step.output.get("error")
            if message:
                st.text(str(message)[:2000])
            rest = {k: val for k, val in step.output.items() if k not in ("message",)}
            if rest:
                st.json(rest, expanded=False)
    if r.calculations:
        st.markdown("**Calculations**")
        for calc_id, calc in r.calculations.items():
            calculation(calc, calc_id == r.calculation_id)
    if r.zooms:
        st.markdown("**Zoomed regions** (where the agent looked, not evidence)")
        columns = st.columns(min(len(r.zooms), 3))
        for i, zoom in enumerate(r.zooms):
            png = r.zoom_images.get(zoom["sha256"])
            if png is None:
                try:
                    png = app.zoom_png(zoom["sha256"])
                except (ValueError, OSError):
                    png = None
            with columns[i % len(columns)]:
                if png:
                    st.image(png, caption=f"p. {zoom['page']} · {zoom['zoom_factor']:.1f}× · box {zoom.get('box')}")
                else:
                    st.caption(f"p. {zoom['page']}: crop not in memory")


def verification_tab(app: B1App, document: Document, v: dict[str, Any], answer: AppAnswer | AgentAnswer) -> None:
    if v["state"] == "placeholder":
        st.caption("Computed on a placeholder reply: these verdicts mean nothing.")
    if isinstance(answer, AppAnswer):
        c, g = answer.result.citations, answer.result.grounding
        citations = {"cited": list(c.cited), "read": list(c.supplied), "not read": list(c.invalid),
                     "off by one": c.off_by_one, "uncited answer": c.missing, "ok": c.ok}
        grounding = {"numeric support": g.numeric_support, "answer numbers": list(g.answer_numbers),
                     "quotes supported": g.quotes_supported, "ok": g.ok}
    else:
        c, g = answer.result.citations, answer.result.grounding
        citations = {"cited": c.get("cited"), "seen": c.get("supplied"), "not seen": c.get("invalid"),
                     "off by one": c.get("off_by_one"), "uncited answer": c.get("missing"), "ok": c.get("ok")}
        grounding = {"numeric support": g.get("numeric_support"), "answer numbers": g.get("answer_numbers"),
                     "derived by the calculator": g.get("derived_numbers"), "quotes supported": g.get("quotes_supported"),
                     "ok": g.get("ok")}
    st.dataframe([{"check": f"citations: {k}", "value": fmt(val)} for k, val in citations.items()]
                 + [{"check": f"grounding: {k}", "value": fmt(val)} for k, val in grounding.items()],
                 hide_index=True, width="stretch")
    marks = located_quotes(v, document)
    rows = []
    for page, quote, score in v["evidence"]:
        try:  # the PDF lock with a timeout, as in the viewer: a long PDF read elsewhere never hangs the page
            located = bool(marks.get(page)) and bool(quote_rects(ViewerLock(app._pdf_lock), str(document.path),
                                                                document.sha256, page, (quote,)))
        except PdfBusy:
            located = None  # not checked now
        rows.append({"page": page, "match": None if score is None else round(score, 3),
                     "found (≥ threshold)": score is not None and score >= v["threshold"],
                     "located for highlight": located, "quote": quote})
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(f"Quote match: fuzzy match of the quote against the page text, threshold {v['threshold']}. "
               "E8 found grounding anti-predictive of correctness: it is a trust signal, not a correctness signal.")


def pages_tab(app: B1App, document: Document, turn: dict[str, Any], v: dict[str, Any],
              answer: AppAnswer | AgentAnswer) -> None:
    pages = v["pages_read"]
    if not pages:
        st.caption("No page was read.")
        return
    if isinstance(answer, AgentAnswer):
        r = answer.result
        how = lambda p: ", ".join(n for n, ps in (("image", r.pages_viewed), ("zoom", [z["page"] for z in r.zooms]),
                                                 ("text", r.pages_text)) if p in ps)
    else:
        dropped = answer.result.dropped_pages
        st.caption(f"Retrieved {answer.result.retrieved_pages}, supplied {answer.result.supplied_pages}"
                   + (f", dropped for context {dropped}" if dropped else "") + f"; BM25 top {len(answer.bm25_pages)} "
                   f"logged beside: {answer.bm25_pages}")
        how = lambda p: "image"
    page = st.selectbox("Page", pages, key=f"text-{turn['id']}", format_func=lambda p: f"{page_ref(app, document, p)} · {how(p)}")
    source = "OCR (may contain errors)" if page in document.ocr_pages else "native text layer"
    st.caption(f"Extracted text, {source}. This is the text the citation and calculator checks use.")
    st.code(app.page_texts(document).get(page, "") or "(no text)", language=None, height=320, wrap_lines=True)


def cost_tab(turn: dict[str, Any], answer: AppAnswer | AgentAnswer) -> None:
    rows: list[dict[str, Any]] = [
        {"item": "mode", "value": answer.mode},
        {"item": "wall-clock time (s)", "value": round(turn["elapsed"], 2)},
        {"item": "charged to the ledger (upper bound, USD)", "value": answer.charged_usd},
        {"item": "observed at list price (USD)", "value": answer.observed_usd},
        {"item": "server spend after this answer (USD)", "value": answer.session_spent_usd},
        {"item": "server ceiling (USD)", "value": answer.session_ceiling_usd},
    ]
    if isinstance(answer, AppAnswer):
        r, reply = answer.result, answer.result.reply
        rows += [{"item": "estimated prompt tokens", "value": r.estimated_prompt_tokens},
                 {"item": "prompt / completion tokens", "value": f"{reply.prompt_tokens} / {reply.completion_tokens}"},
                 {"item": "request cost bound (USD)", "value": r.cost_upper_usd},
                 {"item": "cache hit", "value": r.cache_hit},
                 {"item": "served model", "value": reply.served_model},
                 {"item": "system fingerprint", "value": reply.system_fingerprint},
                 {"item": "finish reason", "value": reply.finish_reason},
                 {"item": "request fingerprint", "value": r.request_fingerprint[:16]}]
    else:
        r = answer.result
        rows += [{"item": "model calls", "value": f"{0 if answer.offline else r.calls} / {r.limits.max_calls}"},
                 {"item": "episode cost bound / observed (USD)",
                  "value": f"${r.cost_upper_usd:.4f} / ${r.cost_observed_usd:.4f}"},
                 {"item": "episode cap (USD)", "value": r.limits.episode_cap_usd},
                 {"item": "agent latency (s)", "value": r.latency_s},
                 {"item": "served models", "value": ", ".join(r.served_models)},
                 {"item": "prompt version", "value": r.prompt_version}]
    def cell(item: str, value: Any) -> str:
        if "USD" in item and isinstance(value, (int, float)) and not isinstance(value, bool):
            return f"${value:.2f}" if "ceiling" in item or "cap" in item else f"${value:.4f}"
        return fmt(value)

    st.dataframe([{"item": row["item"], "value": cell(row["item"], row["value"])} for row in rows],
                 hide_index=True, width="stretch")
    if isinstance(answer, AgentAnswer):
        st.caption("Per-call token counts and fingerprints are in the run log (agent_call records).")
    if answer.identity_warning:
        st.warning(f"Model identity: {answer.identity_warning}")


def compare_tab(app: B1App, turn: dict[str, Any], v: dict[str, Any], answer: AppAnswer | AgentAnswer) -> None:
    other = "b1" if turn["workflow"] == "agent" else "agent"
    other_turn = turn.get("compare")
    if other_turn is None:
        bound = app.agent_limits.episode_cap_usd if other == "agent" else app.per_request_ceiling_usd
        paid = f" (paid, at most {usd(bound, 2)})" if app.live else ""
        st.button(f"Answer the same question with {WORKFLOWS[other]}{paid}", key=f"compare-{turn['id']}",
                  on_click=st.session_state.__setitem__, args=("compare_request", turn["id"]))
        st.caption("A same-question comparison of two runs is an illustration, not an evaluation: "
                   "notebook 11 holds the measured comparison.")
        return
    columns = [(turn, v, answer)]
    if other_turn["answer"] is not None:
        columns.append((other_turn, view_of(other_turn["answer"]), other_turn["answer"]))
    rows = []
    for label, get in (("answer", lambda t, w, a: w["text"] if w["state"] != "placeholder" else "(placeholder)"),
                       ("state", lambda t, w, a: w["state"]),
                       ("cited pages", lambda t, w, a: w["cited"]),
                       ("pages seen", lambda t, w, a: w["pages_read"]),
                       ("quotes found", lambda t, w, a: f"{sum(1 for _, _, s in w['evidence'] if s is not None and s >= w['threshold'])}/{len(w['evidence'])}"),
                       ("model calls", lambda t, w, a: w["calls"]),
                       ("time (s)", lambda t, w, a: round(t["elapsed"], 1)),
                       ("charged (USD)", lambda t, w, a: a.charged_usd)):
        rows.append({"": label, **{WORKFLOWS[t["workflow"]]: str(get(t, w, a)) for t, w, a in columns}})
    st.dataframe(rows, hide_index=True, width="stretch")
    if other_turn["answer"] is None:
        st.error(f"{WORKFLOWS[other]}: {md_amounts(other_turn['error'])}")


# --- document viewer ---------------------------------------------------------------------------------


def _step_page(delta: int, count: int) -> None:
    ss = st.session_state
    ss.view_page = min(max(int(ss.view_page) + delta, 1), count)


@st.fragment
def viewer(app: B1App, document: Document) -> None:
    """Toolbar, page and position. The keyed widgets are drawn on every run, so Streamlit never discards their
    state; only reading the PDF is skipped while another task holds the app's PDF lock for longer than PDF_WAIT_S."""
    ss = st.session_state
    for key, value in VIEW_DEFAULTS:  # a fragment rerun does not pass through init_state()
        ss.setdefault(key, value)
    busy = False  # set when the PDF lock stays held (an index build, OCR): never while a question waits on the model
    count = document.page_count
    ss.view_page = min(max(int(ss.view_page), 1), count)
    page = ss.view_page
    marks = ss.view_marks.get(page, []) if ss.view_sha == document.sha256 else []
    lock, path = ViewerLock(app._pdf_lock), str(document.path)
    recentre = ss.pop("view_recentre", False)
    try:
        rects = quote_rects(lock, path, document.sha256, page, tuple(marks)) if marks else ()
        if recentre and rects:
            width, height = page_size(lock, path, document.sha256, page)
            first = next((found for quote in marks for found in [quote_rects(lock, path, document.sha256, page, (quote,))]
                          if found), rects)  # a wrapped quote has one box per line: centre on all of them
            x0, y0 = min(r[0] for r in first), min(r[1] for r in first)
            x1, y1 = max(r[2] for r in first), max(r[3] for r in first)
            ss.view_x, ss.view_y = round(50 * (x0 + x1) / width), round(50 * (y0 + y1) / height)
    except PdfBusy:
        busy, rects = True, ()
        ss.view_recentre = recentre  # keep the request for the next run

    with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
        st.button("", icon=":material/chevron_left:", key="view_prev", on_click=_step_page, args=(-1, count),
                  disabled=page <= 1, help="Previous page")
        st.number_input("Page", min_value=1, max_value=count, step=1, key="view_page", width=80,
                        label_visibility="collapsed")
        st.button("", icon=":material/chevron_right:", key="view_next", on_click=_step_page, args=(1, count),
                  disabled=page >= count, help="Next page")
        st.segmented_control("Zoom", list(ZOOMS), key="view_zoom", width="content", label_visibility="collapsed")
    zoom = ZOOMS.get(ss.view_zoom or "Fit", 1.0)
    with st.container(height=560, border=True, key="page_pane_zoom" if zoom > 1 else "page_pane"):
        image = None
        if not busy:
            try:
                image = render_view(lock, path, document.sha256, ss.view_page, zoom, ss.view_x / 100, ss.view_y / 100,
                                    rects)
            except PdfBusy:
                busy = True
        if busy:
            st.caption(f"p. {ss.view_page}: the PDF is being read by another task (an index build or a scanned "
                       "page's OCR); the page appears when it has finished.")
            st.button("Show the page", key="view_retry", icon=":material/refresh:")
        else:
            st.image(image, width="stretch")
    if zoom > 1:
        left, right = st.columns(2)
        left.slider("Horizontal position", 0, 100, key="view_x", format="%d%%")
        right.slider("Vertical position", 0, 100, key="view_y", format="%d%%")
    if busy:
        return
    try:
        note_caption(app, document, ss.view_page, count, marks, rects, lock, path)
    except PdfBusy:
        pass


def note_caption(app: B1App, document: Document, page: int, count: int, marks: list[str], rects: tuple,
                 lock: ViewerLock, path: str) -> None:
    ss = st.session_state
    note = f"{page_ref(app, document, ss.view_page)} of {count}"
    if ss.view_page in document.ocr_pages:
        note += (" · scanned page: no text positions, so the evidence is shown at page level" if marks
                 else " · scanned page (text from OCR)")
    elif rects:
        located = sum(1 for quote in marks if quote_rects(lock, path, document.sha256, ss.view_page, (quote,)))
        note += f" · {located} supporting quote{'s' if located > 1 else ''} located and highlighted on the page"
    elif marks:
        note += " · the quote matched the page text but could not be located exactly: page-level evidence"
    st.caption(note)


# --- page ------------------------------------------------------------------------------------------


VIEW_DEFAULTS = (("view_sha", None), ("view_page", 1), ("view_zoom", "Fit"), ("view_x", 50), ("view_y", 0),
                 ("view_marks", {}))


def init_state() -> None:
    ss = st.session_state
    for key, value in (("threads", {}), ("workflow", "b1"), ("research", False), ("source", "Sample filing"),
                       *VIEW_DEFAULTS):
        ss.setdefault(key, value)


def main() -> None:
    st.set_page_config(page_title="VisualDoc AI", page_icon=":material/description:", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    app = current_app()
    samples = available_samples()
    document = sidebar(app, samples)
    if document is None:
        st.info("Choose a sample filing or upload a PDF in the left panel.")
        return
    ss = st.session_state
    if ss.view_sha != document.sha256:  # another document: its own conversation, and the viewer starts over
        ss.view_sha, ss.view_page, ss.view_marks, ss.view_x, ss.view_y = document.sha256, 1, {}, 50, 0
        ss.pop("pending", None)
        ss.pop("compare_request", None)
        thread = ss.threads.get(document.sha256) or []
        if thread:
            focus_turn(document, thread[-1])
    chat, view = st.columns([1, 1], gap="medium")
    with chat:
        conversation(app, document, samples)
    with view:
        viewer(app, document)


if __name__ == "__main__":
    main()
