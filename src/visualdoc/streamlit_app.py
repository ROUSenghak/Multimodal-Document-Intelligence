"""VisualDoc AI: the Streamlit product UI over ``B1App`` and ``conversation`` (the measured modules are untouched).

Run (from the repository root):

    scripts/run_demo.sh                   # offline: documents, search and the viewer run; no answer is generated
    VISUALDOC_LIVE=1 scripts/run_demo.sh  # live: paid calls to the reader, under the spend ceiling

Settings come from the environment, read once when the server starts:
- VISUALDOC_LIVE=1                     live answers (needs OPENAI_API_KEY; paid). Without the key the server starts
                                       offline and the page says why.
- VISUALDOC_CHAT=0                     conversational replies off by default (each question answered on its own, as
                                       evaluated); the Settings panel switches it per browser session
- VISUALDOC_DEMO_DATA_DIR              caches, uploads, indexes and logs (default data/cache/demo, git-ignored)
- VISUALDOC_SESSION_CEILING_USD        spend ceiling of the server process on the charged upper bound (default 1.00)
- VISUALDOC_DEVICE                     encoder device: cuda (default when available), mps (default on Apple
                                       silicon), cpu, or off (keyword search only). Without torch or the local
                                       ColQwen2 checkpoint the encoder is off.
- VISUALDOC_ENCODER_CONDITION          cuda-torch2.14 on the GPU (default there), e5 otherwise

Layout: the sidebar lists the documents (samples and uploads) and holds the settings; the centre holds one
conversation per document; the right column is a page viewer driven by the citations. Each answer shows its text,
its calculation, its source pages and a collapsed "View evidence". Costs, tokens, model names, retrieval scores and
traces appear only under "Technical details", which the Settings panel turns on.

Every answer comes from B1App's public methods (open_document, save_upload, visual_retriever, has_visual_index,
start_index_job, ask, ask_agent, page_texts, zoom_png); every guard is the application's own. Quick answer is B1,
Deep analysis is the agent. With conversational replies on (``conversation``), a follow-up is rewritten into a
standalone question before retrieval and the verified answer is worded as a reply, checked against the evidence.
This file adds presentation, and two things the application leaves to its caller: questions are serialised
across browser sessions (one lock), and each document is opened once per server instead of on every rerun. The
viewer renders pages from the PDF itself and draws a highlight only where PyMuPDF finds a quote that the
grounding check matched on that page.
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

from visualdoc import conversation
from visualdoc.answering import LUNA_PROFILE, NOT_ANSWERABLE
from visualdoc.agent import AgentLimits
from visualdoc.app import (MAX_QUESTION_CHARS, REPO_ROOT, AgentAnswer, AppAnswer, B1App, Cancelled,
                           CostRefused, DeadlineExceeded, Document, PoolDocumentRefused, UnavailableRetriever)
from visualdoc.retrieval import BM25Index

SAMPLES_DIR = REPO_ROOT / "data" / "external" / "independent_filings" / "pdfs"
# Independent public filings (v1.1.0): companies outside FinanceBench, TAT-DQA and MMLongBench-Doc, and outside the
# acceptance set (data/external/independent_filings/manifest.json gives URLs and SHA-256). The suggested questions are
# demonstrations checked against the filings, not evaluation items.
SAMPLES: dict[str, list[str]] = {
    "mattel_2024_q4_release": ["What were Mattel's fourth-quarter 2024 net sales?",
                               "What is Mattel's 2025 guidance for adjusted EPS?",
                               "What share of full-year 2024 net sales came from North America?"],
    "starbucks_fy2024_ar": ["What were Starbucks' total net revenues in fiscal 2024?",
                            "How many stores did Starbucks operate at the end of fiscal 2024?"],
    "tractorsupply_2024_ar": ["What were Tractor Supply's net sales in fiscal 2024?",
                              "How many Tractor Supply stores were open at the end of fiscal 2024?"],
}
SAMPLE_TITLES = {"mattel_2024_q4_release": "Mattel · Q4 2024 results",
                 "starbucks_fy2024_ar": "Starbucks · 2024 annual report",
                 "tractorsupply_2024_ar": "Tractor Supply · 2024 annual report"}
WORKFLOWS = {"b1": "Quick answer", "agent": "Deep analysis"}
WORKFLOW_HELP = {"b1": "Fast answers from the most relevant pages.",
                 "agent": "Searches across pages and performs calculations."}
CALCULATED = {"What share of full-year 2024 net sales came from North America?"}  # suggestions asked in Deep analysis
ZOOMS = {"Fit": 1.0, "150%": 1.5, "200%": 2.0, "300%": 3.0}
VIEW_WIDTH_PX = 1600  # rendered width of a whole page at "Fit"
MAX_TURNS = 20  # per document; older turns are dropped (agent turns hold zoom images)
BRAND = """<div class="vd-brand"><svg width="22" height="22" viewBox="0 0 24 24" aria-hidden="true">
<path d="M6 2.5h8.5L19.5 7.5V20a1.5 1.5 0 0 1-1.5 1.5H6A1.5 1.5 0 0 1 4.5 20V4A1.5 1.5 0 0 1 6 2.5z" fill="none"
 stroke="currentColor" stroke-width="1.4"/><rect x="7.5" y="11" width="9" height="3.2" rx=".6" fill="#60A5FA"
 opacity=".9"/><path d="M7.5 8h5M7.5 17h7" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></svg>
<span>VisualDoc</span></div>"""
CSS = """<style>
.block-container {padding: 2.2rem 1.6rem .4rem; max-width: none;}
[data-testid="stHeader"] {background: transparent; height: 2.2rem; min-height: 2.2rem;}
[data-testid="stSidebarHeader"] {height: 2.2rem;}
[data-testid="stSidebarCollapseButton"] {visibility: visible !important; opacity: .7;}
.vd-brand {display: flex; align-items: center; gap: .5rem; font-family: "Source Serif 4", "Source Serif Pro", Georgia,
  serif; font-size: 1.25rem; font-weight: 600; letter-spacing: -.01em; margin: -.4rem 0 .9rem;}
.vd-label {font-size: .8rem; font-weight: 600; color: #475569; margin: .2rem 0 .1rem;}
[class*="st-key-doc-"] button, [class*="st-key-suggest-"] button {justify-content: flex-start; text-align: left;}
[class*="st-key-doc-"] button > div, [class*="st-key-suggest-"] button > div {justify-content: flex-start; width: 100%;}
[class*="st-key-doc-"] button {padding: .3rem .6rem; min-height: 2.1rem;}
[class*="st-key-doc-"] button p {font-size: .9rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.st-key-chat_pane, div:has(> .st-key-chat_pane) {height: calc(100vh - 17.4rem) !important; flex: 0 0 auto !important; min-height: 260px;}
[class*="st-key-user-"] {margin-left: auto; width: fit-content !important; max-width: 85%; padding: .5rem .9rem;
  background: #E8F0FE; border-radius: 14px 14px 4px 14px;}
[class*="st-key-user-"] [data-testid="stMarkdownContainer"], [class*="st-key-user-"] p {margin: 0 !important;}
[class*="st-key-bot-"] {padding: .1rem .1rem 1rem; gap: .7rem;}
[class*="st-key-bot-"] blockquote {margin: .2rem 0; font-size: .92rem;}
[class*="st-key-bot-"] [data-testid="stExpander"] details {border: none; background: transparent;}
[class*="st-key-bot-"] [data-testid="stExpander"] summary {padding: .1rem .5rem .1rem 0; background: transparent; width: fit-content; color: #1D4ED8; font-size: .92rem;}
[class*="st-key-bot-"] [data-testid="stExpander"] summary p {font-size: .92rem;}
[class*="st-key-calc-"] {border-left: 3px solid #BFD3F8; padding: .1rem 0 .1rem .9rem; gap: .15rem;}
[class*="st-key-calc-"] p, [class*="st-key-calc-"] [data-testid="stMarkdownContainer"] {margin: 0 !important;}
[class*="st-key-cite-"] button {min-height: 2rem; padding: .15rem .7rem;}
[class*="st-key-cite-"] button p {font-size: .9rem;}
.st-key-composer {padding-top: .2rem; gap: .5rem;}
.st-key-page_pane, .st-key-page_pane_zoom {background: #F1F5FB; padding: .5rem;}
.st-key-page_pane, div:has(> .st-key-page_pane) {height: calc(100vh - 10rem) !important; flex: 0 0 auto !important; min-height: 300px;}
.st-key-page_pane_zoom, div:has(> .st-key-page_pane_zoom) {height: calc(100vh - 15rem) !important; flex: 0 0 auto !important; min-height: 260px;}
.st-key-view_page [data-testid="stNumberInputStepDown"], .st-key-view_page [data-testid="stNumberInputStepUp"] {display: none;}
</style>"""


# --- application, locks and caches (shared by every browser session of this server) -------------------


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@st.cache_resource(show_spinner="Starting VisualDoc…")
def get_app() -> B1App:
    """One application, and so one spend ledger, for the whole server process.

    Live mode without a key (or without the openai package) starts offline instead of failing, and records why.
    """
    data_dir = Path(os.environ.get("VISUALDOC_DEMO_DATA_DIR") or REPO_ROOT / "data" / "cache" / "demo")
    options = dict(data_dir=data_dir, encoder=make_encoder(data_dir),
                   session_ceiling_usd=_env_float("VISUALDOC_SESSION_CEILING_USD", 1.00))
    try:
        return B1App(live=os.environ.get("VISUALDOC_LIVE") == "1", **options)
    except RuntimeError as error:
        print(f"VisualDoc: live answers off: {error}", file=sys.stderr)
        app = B1App(live=False, **options)
        app.__dict__["startup_problem"] = str(error)
        return app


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


def reply_markdown(text: str) -> str:
    """A checked reply as Markdown: currency `$` escaped (no LaTeX), page citations as small badges."""
    return conversation.PAGE_CITATION.sub(lambda m: f":gray-badge[{m.group(1)}]", md_amounts(text))


def answer_text(answer: Any) -> str:
    return "; ".join(str(item) for item in answer) if isinstance(answer, list) else str(answer)


def friendly_error(error: BaseException, app: B1App | None = None, filename: str | None = None) -> str:
    """The error's message without server paths or content-hash file names."""
    text = str(error) or type(error).__name__
    for root in filter(None, [str(app.data_dir) if app else None, str(REPO_ROOT)]):
        text = text.replace(root + os.sep, "").replace(root, "")
    return re.sub(r"'?[^\s']*[0-9a-f]{64}\.pdf'?", filename or "the uploaded file", text)


def plain_failure(error: BaseException, app: B1App | None = None) -> str:
    """What went wrong with a model call, in words a user can act on (openai errors are matched by name and status)."""
    status = getattr(error, "status_code", None)
    text = friendly_error(error, app)
    words = f"{type(error).__name__} {text}".lower()
    if status == 401 or "authentication" in words or "api key" in words or "invalid_api_key" in words:
        return "The model service rejected the API key. Check OPENAI_API_KEY and restart VisualDoc."
    if status == 404 or "model_not_found" in words or "does not exist" in words:
        return f"The answer model ({LUNA_PROFILE.model}) is not available to this API key."
    if status == 429 or "ratelimit" in words or "rate limit" in words or "quota" in words:
        return "The model service is refusing requests for now (rate limit or exhausted quota). Wait a moment and retry."
    if "timeout" in words or "timed out" in words:
        return "The model did not answer in time. Try again; if it keeps happening, the service may be slow."
    if "connection" in words or isinstance(error, ConnectionError):
        return "VisualDoc could not reach the model service. Check the internet connection and try again."
    return f"The model call failed ({text[:300]})."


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


def document_summary(document: Document) -> str:
    """'20 pages', and how many of them are scanned: their text comes from OCR and can contain errors."""
    scanned = len(document.ocr_pages)
    if scanned == 0:
        return f"{document.page_count} pages"
    which = "all scanned" if scanned == document.page_count else f"{scanned} scanned"
    return f"{document.page_count} pages · {which} (text from OCR)"


def sample_title(name: str) -> str:
    return SAMPLE_TITLES.get(name, name.replace("_", " "))


def page_ref(app: B1App, document: Document, page: int) -> str:
    """'Page 54', or 'Page 54 (printed 51)' when the PDF defines page labels. Pages are 1-based PDF indices."""
    if not 1 <= page <= document.page_count:  # a model can cite any number: never index the PDF with it
        return f"Page {page} (not in this document)"
    try:
        label = page_label(ViewerLock(app._pdf_lock), str(document.path), document.sha256, page)
    except PdfBusy:  # a long PDF read elsewhere: the printed label can wait
        label = ""
    return f"Page {page}" + (f" (printed {label})" if label and label != str(page) else "")


def fmt(value: Any, usd_amount: bool = False) -> str:
    """A table cell for technical details: lists joined, booleans as yes/no, nothing as '–' (no Python reprs)."""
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


def row_rects(words: list[tuple], quote: str) -> list[pymupdf.Rect]:
    """A quote that runs along one table row, whose cells are separate text blocks that search_for cannot join.

    Words are grouped into visual rows and read left to right; the quote must match exactly, spaces aside.
    """
    rows: dict[int, list[tuple]] = {}
    for word in words:
        centre = (word[1] + word[3]) / 2
        row = next((y for y in rows if abs(y - centre) <= 2), round(centre))
        rows.setdefault(row, []).append(word)
    target, found = "".join(quote.split()), []
    for row in rows.values():
        row.sort(key=lambda word: word[0])
        for i in range(len(row)):
            text = ""
            for j in range(i, len(row)):
                text += row[j][4]
                if text == target:
                    found.append(pymupdf.Rect(row[i][0], min(w[1] for w in row[i:j + 1]),
                                              row[j][2], max(w[3] for w in row[i:j + 1])))
                if not target.startswith(text):
                    break
    return found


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
            for rect in pdf_page.search_for(quote) or row_rects(pdf_page.get_text("words"), quote):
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
                           fill=(255, 205, 40, 95), outline=(214, 140, 0, 255), width=max(2, round(zoom)))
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

WARNING_WORDS = {  # the agent's warnings in user terms; an unknown one is shown as it is
    "the answer's number does not appear on the cited pages and was not computed by the calculator":
        "The figure in this answer was not found on the source pages and was not calculated. Check it before using it.",
    "a cited page is scanned: its text comes from OCR and may contain errors":
        "A source page is scanned. Its text was read by OCR and can contain errors.",
    "the formula was written by the model: check that it matches the intended definition": "",  # in calculation_note
}



def view_of(answer: AppAnswer | AgentAnswer) -> dict[str, Any]:
    """The fields the conversation shows, for a B1 answer or an agent episode."""
    if isinstance(answer, AppAnswer):
        r, reply = answer.result, answer.result.reply
        evidence = [(item.page, item.quote) for item in reply.evidence]
        scores = [score for _, score in r.grounding.quote_scores]
        v = dict(workflow="b1", text=answer_text(reply.answer), raw=reply.answer, error=reply.error,
                 cited=list(reply.cited_pages), threshold=r.grounding.threshold,
                 numeric_support=r.grounding.numeric_support, citations_ok=r.citations.ok,
                 invalid=list(r.citations.invalid), pages_read=list(r.supplied_pages), retriever=r.retriever,
                 fallback_reason=r.fallback_reason, calculation=None, warnings=[],
                 calls=0 if answer.offline or r.cache_hit else 1, cache_hit=r.cache_hit)
        if any(page in answer.document.ocr_pages for page in reply.cited_pages):
            v["warnings"].append("A source page is scanned. Its text was read by OCR and can contain errors.")
    else:
        r = answer.result
        evidence = [(item["page"], item["quote"]) for item in r.evidence]
        scores = [score for _, score in r.grounding.get("quote_scores", [])]
        v = dict(workflow="agent", text=answer_text(r.answer), raw=r.answer, error=r.error, cited=list(r.cited_pages),
                 threshold=r.grounding.get("threshold", 0.9), numeric_support=r.grounding.get("numeric_support"),
                 citations_ok=bool(r.citations.get("ok")), invalid=list(r.citations.get("invalid", [])),
                 pages_read=list(r.pages_seen), retriever=r.retriever, fallback_reason=r.retrieval_fallback_reason,
                 calculation=r.calculations.get(r.calculation_id) if r.calculation_id else None,
                 warnings=[plain for warning in r.warnings if (plain := WARNING_WORDS.get(warning, warning))], calls=0 if answer.offline else r.calls, cache_hit=False)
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


SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥"}
SCALE_WORDS = {"thousands": " thousand", "millions": " million", "billions": " billion"}


def amount(value: str, unit: str | None, scale: str | None) -> str:
    """A figure with its unit: ('3,168.1', 'USD', 'millions') → '$3,168.1 million'."""
    signed = re.sub(r"[^\d.,()-]", "", str(value).replace("−", "-"))  # reports print '$ (45.3)' as well as '($45.3)'
    negative, unit = signed.startswith(("-", "(")), unit or ""
    text = re.sub(r"[^\d.,]", "", signed)
    whole, dot, decimals = text.partition(".")
    if whole.isdigit() and len(whole) > 3:
        text = f"{int(whole):,}{dot}{decimals}"
    currency, _, per = unit.partition(" per ")
    number = ("−" if negative else "") + SYMBOLS.get(currency, "") + text + SCALE_WORDS.get(scale or "", "")
    if unit == "percent":
        return number + "%"
    if unit == "ratio":
        return number
    name = "" if currency in SYMBOLS else f" {currency}"
    return number + name + (f" per {per}" if per else "")


def calc_value(calc: dict[str, Any]) -> str:
    if calc.get("unit") == "ratio" and re.search(r"\*\s*100\s*$", calc.get("formula") or ""):
        return amount(calc["result"], "percent", None)  # the calculator types any quotient as a ratio
    return amount(calc["result"], calc.get("unit"), calc.get("scale"))


def calc_expression(calc: dict[str, Any]) -> str:
    """The formula with the printed figures in it: 'na / total * 100' → '(3,168.1 / 5,380) × 100'."""
    operands = {o["id"]: o for o in calc.get("operands", [])}
    formula = calc.get("formula") or ""
    if calc.get("mode") == "metric" or not set(re.findall(r"[a-z][a-z0-9_]*", formula)) <= set(operands):
        formula = formula.replace("_", " ")  # a named metric: its roles are already words
    else:
        mixed = len({(o["unit"], o["scale"]) for o in operands.values()}) > 1  # then each figure needs its unit

        def figure(match: re.Match) -> str:
            o = operands[match.group()]
            text = amount(o["value"], o["unit"] if mixed else "ratio", o["scale"] if mixed else None)
            return f"({text})" if text.startswith("−") else text

        formula = re.sub(r"[a-z][a-z0-9_]*", figure, formula)
    formula = re.sub(r"^([^()*+-]+ / [^()*+-]+) \* 100$", r"(\1) * 100", formula)
    return formula.replace("*", "×")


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


def shown_text(turn: dict[str, Any]) -> str | None:
    """What the user read for an answered turn (the conversation history for follow-ups), else None."""
    if turn["answer"] is None:
        return None
    v = view_of(turn["answer"])
    if v["state"] == "answer":
        return (turn.get("reply") or {}).get("text") or v["text"]
    if v["state"] == "abstain":
        return "The pages read do not answer this."
    return None


def history_of(thread: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return [(turn["question"], text) for turn in thread if (text := shown_text(turn)) is not None]


# --- asking --------------------------------------------------------------------------------------------


def rankings(app: B1App, document: Document, question: str) -> dict[str, Any]:
    """Top-10 visual and BM25 rankings with scores, recomputed for technical details (the query embedding is cached)."""
    out: dict[str, Any] = {"bm25": BM25Index(app.page_texts(document)).rank(question)[:10]}
    try:
        retriever = app.visual_retriever(document)
        out["visual"] = [(page, float(score)) for page, score in retriever.rank(question)[:10]]
    except Exception as error:  # no index, other encoder condition, encoder busy: the reason is the result
        out["visual_error"] = friendly_error(error, app)
    return out


def run_question(app: B1App, document: Document, question: str, workflow: str,
                 thread: list[dict[str, Any]] | None = None, *, history: list[tuple[str, str]] | None = None,
                 chat: bool = False, cancel: threading.Event | None = None, progress: Any = None) -> dict[str, Any]:
    """Ask once and keep everything the conversation shows; an exception becomes the turn's error.

    With ``chat`` (live only), a follow-up is first rewritten into a standalone question from ``history``, and a
    verified answer is worded as a reply that must pass ``conversation.check_reply``; without it, the question goes
    to the reader as typed, as evaluated. ``progress`` receives each stage as it starts (and the agent's steps).

    With ``thread``, the turn is stored, and the viewer focused, before this returns: a click during a
    long call makes Streamlit rerun at the caller's next ``st`` call, which must not lose a paid answer.
    Without it no ``st`` call is made, so a worker thread may run it (``start_job``).
    """
    turn: dict[str, Any] = {"id": uuid.uuid4().hex[:10], "question": question, "standalone": question,
                            "workflow": workflow, "answer": None, "reply": None, "error": None, "elapsed": 0.0,
                            "charged": 0.0, "ranking": None, "compare": None}

    def note(record: dict[str, Any]) -> None:
        if progress is not None:
            progress(record)

    chat = chat and app.live
    with ask_lock(app):
        spent = app.spent_usd
        started = time.perf_counter()
        try:
            if chat and history:
                note({"stage": "rewrite"})
                turn["standalone"] = conversation.standalone_question(app, document.name, history, question)
                if cancel is not None and cancel.is_set():
                    raise Cancelled  # stopped during the rewrite: the reader is not called
            note({"stage": "read"})
            asked = turn["standalone"]
            turn["answer"] = (app.ask_agent(document, asked, cancel=cancel, progress=progress) if workflow == "agent"
                              else app.ask(document, asked, cancel=cancel))
            v = view_of(turn["answer"])
            if chat and v["state"] == "answer" and not (cancel is not None and cancel.is_set()):
                note({"stage": "reply"})
                try:
                    turn["reply"] = conversation.reply(
                        app, document_name=document.name, history=history or [], message=question, question=asked,
                        answer=v["raw"], cited=v["cited"], calculation=v["calculation"],
                        evidence=[(p, q, s is not None and s >= v["threshold"]) for p, q, s in v["evidence"]],
                        page_texts=app.page_texts(document))
                except Exception as error:  # the verified answer stands; only its wording failed
                    turn["reply"] = {"text": None, "problems": [], "cached": False, "failed": plain_failure(error, app)}
        except Cancelled:
            turn["error"] = "Stopped by you before the reader's model call was sent."
        except DeadlineExceeded as error:
            turn["error"] = f"No answer: {friendly_error(error, app)}."
        except CostRefused as error:
            turn["error"] = "This question was not sent: it would go over the spending limit of this session."
            turn["error_detail"] = friendly_error(error, app)
        except (ValueError, PermissionError) as error:
            turn["error"] = friendly_error(error, app)
        except Exception as error:  # an API or network failure (openai errors are plain Exceptions)
            turn["error"] = plain_failure(error, app)
            turn["error_detail"] = f"{type(error).__name__}: {friendly_error(error, app)[:400]}"
        turn["elapsed"] = time.perf_counter() - started
        turn["charged"] = round(app.spent_usd - spent, 9)
        if turn["error"] and turn["charged"] > 0:
            turn["charge_note"] = (f"The cost upper bound of this call ({usd(turn['charged'])}) stays charged: "
                                   "a failed call may still be billed.")
        if turn["answer"] is not None:
            turn["ranking"] = rankings(app, document, turn["standalone"])
    if thread is not None:
        thread.append(turn)
        del thread[:-MAX_TURNS]
        focus_turn(document, turn)
    return turn


def start_job(app: B1App, document: Document, question: str, workflow: str,
              history: list[tuple[str, str]] | None = None, chat: bool = False) -> dict[str, Any]:
    """Answer in a worker thread, so the page can show progress and a Stop button meanwhile (v1.1.0)."""
    job: dict[str, Any] = {"id": uuid.uuid4().hex[:10], "sha": document.sha256, "name": document.name,
                           "question": question, "workflow": workflow, "cancel": threading.Event(), "steps": [],
                           "turn": None, "started": time.perf_counter()}

    def work() -> None:
        job["turn"] = run_question(app, document, question, workflow, history=history, chat=chat,
                                   cancel=job["cancel"], progress=job["steps"].append)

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


STAGES = {"rewrite": "Understanding the follow-up", "read": "Finding and reading the relevant pages",
          "reply": "Checking the figures and writing the answer"}
STEP_LABELS = {"search_pages": "searched the document", "read_pages": "read more pages", "extract_text": "read a page's text",
               "zoom_region": "looked closer at a page", "calculate": "used the calculator", "finish": "wrote the answer",
               "finish_rejected": "revised the answer after a check", "protocol_error": "retried an incomplete reply",
               "api_error": "model call failed", "timeout": "model call timed out"}


def progress_text(job: dict[str, Any]) -> str:
    """What has actually happened so far: the stages started (✓ done, ⋯ running) and the agent's own steps."""
    elapsed = time.perf_counter() - job["started"]
    stages = [i for i, record in enumerate(job["steps"]) if "stage" in record]
    lines, done = [f"**Working on it** · {elapsed:.0f} s"], []
    for i, record in enumerate(job["steps"]):
        if "stage" in record:
            lines.append(("⋯ " if i == stages[-1] else "✓ ") + STAGES.get(record["stage"], record["stage"]))
        else:
            action = record.get("action") or record.get("status") or "model call"
            done.append(STEP_LABELS.get(action, action.replace("_", " ")))
    if done:  # each kind of step once, in order
        lines.append(":gray[" + ", ".join(dict.fromkeys(done)).capitalize() + "]")
    if job["cancel"].is_set():
        lines.append("Stopping when the current step returns.")
    return "  \n".join(lines)


def scroll_to_latest() -> None:
    """Show the end of the conversation. More than once, because an answer's height settles late."""
    st.html(f"<script>/* {uuid.uuid4().hex} */ for (const ms of [150, 500, 1000]) setTimeout(() => {{const pane = "
            "document.querySelector('.st-key-chat_pane'); if (pane) pane.scrollTop = pane.scrollHeight;}, ms)"
            "</script>", unsafe_allow_javascript=True)


def job_panel() -> None:
    """The running question: progress until it ends, a Stop button, then the page reruns with the answer."""
    ss = st.session_state
    job = ss.job
    with st.container(key=f"user-{job['id']}"):
        st.markdown(md(job["question"]))
    with st.container(key=f"bot-{job['id']}"):
        area = st.empty()
        if st.button("Stop", key=f"stop-{job['id']}", icon=":material/stop_circle:", type="tertiary",
                     disabled=job["cancel"].is_set()):
            job["cancel"].set()
        scroll_to_latest()
        while job["thread"].is_alive():  # a click elsewhere reruns the page here; the job keeps running
            area.markdown(progress_text(job))
            time.sleep(0.25)
    ss.scroll_chat = True
    st.rerun()  # main() stores the answer before it draws the page


def focus_viewer(document: Document, page: int, marks: dict[int, list[str]]) -> None:
    """Show a page in the viewer, with the quotes to highlight; the viewer centres a zoom on the first one."""
    ss = st.session_state
    ss.view_sha, ss.view_page, ss.view_marks, ss.view_recentre = document.sha256, int(page), marks, True
    ss.viewer_open = True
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


# --- sidebar: documents, settings, status -------------------------------------------------------------


def select(choice: tuple[str, str]) -> None:
    st.session_state.selected = choice


def sidebar(app: B1App, samples: dict[str, tuple[Path, list[str]]]) -> None:
    ss = st.session_state
    with st.sidebar:
        st.markdown(BRAND, unsafe_allow_html=True)
        st.html('<div class="vd-label">Documents</div>')
        uploads = ss.setdefault("uploads", {})
        for name in samples:
            st.button(sample_title(name), key=f"doc-{name}", icon=":material/article:", width="stretch",
                      type="secondary" if ss.selected == ("sample", name) else "tertiary",
                      on_click=select, args=(("sample", name),))
        for file_id, item in uploads.items():
            if isinstance(item, Document):
                st.button(md(item.name), key=f"doc-up-{file_id}", icon=":material/upload_file:", width="stretch",
                          type="secondary" if ss.selected == ("upload", file_id) else "tertiary",
                          on_click=select, args=(("upload", file_id),))
        upload = st.file_uploader("Upload a PDF", type=["pdf"], key="upload", label_visibility="collapsed",
                                  help=f"Up to {app.max_upload_bytes // 2**20} MB and {app.max_pages} pages. "
                                       "Files stay on this computer; live answers send the selected pages to the "
                                       "model provider.")
        if upload is not None and upload.file_id not in uploads:
            try:
                with st.spinner("Checking the PDF…"):
                    uploads[upload.file_id] = app.save_upload(upload.getvalue(), upload.name)
            except (ValueError, PermissionError, PoolDocumentRefused, OSError) as error:
                uploads[upload.file_id] = friendly_error(error, app, upload.name)
            else:
                ss.selected = ("upload", upload.file_id)
                st.rerun()
        if upload is not None and isinstance(uploads.get(upload.file_id), str):
            st.error(md(uploads[upload.file_id]))



def settings(app: B1App, document: Document | None) -> None:
    """The end of the sidebar, drawn once the document is known: settings, page search, live status."""
    with st.sidebar:
        st.space("medium")
        with st.expander("Settings", icon=":material/tune:"):
            st.toggle("Conversational replies", key="chat_mode",
                      help="Understands follow-up questions and writes answers in plain language, checked against "
                           "the evidence. Off: each question is answered on its own.")
            st.toggle("Show technical details", key="research",
                      help="Adds a section under each answer with search scores, steps, checks, model and cost")
            if document is not None:
                index_panel(app, document)
        status_line(app)


def status_line(app: B1App) -> None:
    if not app.live:
        st.caption(":orange[●] Offline: you can search and read documents, but no answers are generated")
    elif st.session_state.research:
        st.caption(f":green[●] Connected · {LUNA_PROFILE.model} · {usd(app.spent_usd)} of "
                   f"{usd(app.session_ceiling_usd, 2)} budget used")
    else:
        st.caption(":green[●] Connected")


def current_document(app: B1App, samples: dict[str, tuple[Path, list[str]]]) -> Document | None:
    """The selected document, opened once per server (the first open of a long filing reads and OCRs it)."""
    ss = st.session_state
    kind, ref = ss.selected or (None, None)
    if kind == "upload":
        item = ss.get("uploads", {}).get(ref)
        return item if isinstance(item, Document) else None
    if kind != "sample" or ref not in samples:
        return None
    path = samples[ref][0]
    try:
        key = (id(app), str(path), path.stat().st_mtime_ns)
        cache = document_cache()
        if key not in cache:
            with st.spinner(f"Preparing {sample_title(ref)}: reading its pages (OCR where there is no text)…"):
                cache[key] = app.open_document(path)
        document = cache[key]
        app.documents.setdefault(document.sha256, document)
        return document
    except (ValueError, PermissionError, PoolDocumentRefused, OSError) as error:
        st.error(md(friendly_error(error, app, path.name)))
        return None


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
        st.caption(":green[●] Page search: visual")
        return
    if status == "busy":
        st.caption(f":orange[●] Page search: visual index ready, but {reason}")
        return
    st.caption(f":orange[●] Page search: keywords. Visual search is unavailable: {reason}")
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


def document_header(document: Document, title: str, busy: bool) -> None:
    ss = st.session_state
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.markdown(f"#### {md(title)}", width="stretch", anchors=False)
        st.button("", key="new_chat", icon=":material/edit_square:", type="tertiary", help="New conversation",
                  disabled=busy or not ss.threads.get(document.sha256),
                  on_click=lambda: ss.threads.__setitem__(document.sha256, []))
        st.button("", key="toggle_viewer", type="tertiary",
                  icon=":material/right_panel_close:" if ss.viewer_open else ":material/right_panel_open:",
                  help="Hide the document" if ss.viewer_open else "Show the document",
                  on_click=lambda: ss.__setitem__("viewer_open", not ss.viewer_open))
    st.caption(document_summary(document))


def conversation_pane(app: B1App, document: Document, title: str, suggestions: list[str]) -> None:
    ss = st.session_state
    job = ss.get("job")
    thread: list[dict[str, Any]] = ss.threads.setdefault(document.sha256, [])
    document_header(document, title, busy=job is not None)
    box = st.container(height=560, border=False, key="chat_pane")
    problem = app.__dict__.get("startup_problem")
    if problem:
        why = ("OPENAI_API_KEY is not set in the server's environment" if "OPENAI_API_KEY" in problem
               else md(problem))
        box.warning(f"Live answers are off: {why}. VisualDoc started in offline mode. Export the key in the "
                    "terminal and restart with VISUALDOC_LIVE=1.", icon=":material/key_off:")
    with st.container(key="composer"):
        question = st.chat_input("Ask a question about this report", key="chat_input", max_chars=MAX_QUESTION_CHARS,
                                 disabled=job is not None)
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.segmented_control("Answer mode", list(WORKFLOWS), key="workflow", format_func=WORKFLOWS.get,
                                 required=True, label_visibility="collapsed", disabled=job is not None,
                                 help="Quick answer reads the most relevant pages once. Deep analysis can search again, read "
                                      "more pages and use a calculator, so it takes longer.")
            st.caption(WORKFLOW_HELP[ss.workflow])
    question = question or ss.pop("pending", None)

    with box:
        if not thread and not question and job is None:
            empty_state(app, document, title, suggestions)
        for turn in thread:
            render_turn(app, document, turn)

        compare = ss.pop("compare_request", None)
        if compare is not None:
            turn = next((t for t in thread if t["id"] == compare), None)
            if turn is not None and turn["compare"] is None:
                other = "b1" if turn["workflow"] == "agent" else "agent"
                with st.spinner(f"Answering with {WORKFLOWS[other]} for comparison…"):
                    turn["compare"] = run_question(app, document, turn["standalone"], other)
                st.rerun()

        if question and job is None:
            job = start_job(app, document, question, ss.workflow, history_of(thread), ss.chat_mode)
        if job is not None and job["sha"] == document.sha256:
            job_panel()
        elif job is not None:
            st.caption(f"A question about {md(job['name'])} is being answered; its answer appears in that "
                       "document's conversation.")
    if ss.pop("scroll_chat", False):  # only after a new turn: a citation click must not move the conversation
        scroll_to_latest()


def empty_state(app: B1App, document: Document, title: str, suggestions: list[str]) -> None:
    ss = st.session_state
    st.space("small")
    st.markdown("Every answer comes with its source pages. Select one to see the evidence highlighted in the report.")
    if not app.live:
        st.caption("Offline: VisualDoc shows the pages it would read for a question, but generates no answer.")

    def use(suggestion: str) -> None:
        ss.pending = suggestion
        if suggestion in CALCULATED:
            ss.workflow = "agent"

    for i, suggestion in enumerate(suggestions):
        st.button(suggestion, key=f"suggest-{document.sha256[:8]}-{i}", icon=":material/arrow_outward:",
                  on_click=use, args=(suggestion,))


def render_turn(app: B1App, document: Document, turn: dict[str, Any]) -> None:
    ss = st.session_state
    with st.container(key=f"user-{turn['id']}"):
        st.markdown(md(turn["question"]))
    with st.container(key=f"bot-{turn['id']}"):
        if turn["answer"] is None:
            st.error(md_amounts(turn["error"]))
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                st.button("Try again", key=f"retry-{turn['id']}", icon=":material/refresh:", type="tertiary",
                          on_click=ss.update, kwargs={"pending": turn["question"], "workflow": turn["workflow"]})
            if ss.research and turn.get("error_detail"):
                st.caption(md(turn["error_detail"]))
            if ss.research and turn.get("charge_note"):
                st.caption(turn["charge_note"])
            return
        answer = turn["answer"]
        v = view_of(answer)
        render_answer(app, document, turn, v, answer)
        if isinstance(answer, AgentAnswer) and (answer.b1_fallback is not None or answer.b1_fallback_error):
            if answer.b1_fallback is not None:
                st.warning("Deep analysis could not finish. This is the quick answer instead:")
                render_answer(app, document, turn, view_of(answer.b1_fallback), answer.b1_fallback, key="fb")
            else:
                st.error(f"Deep analysis could not finish, and Quick answer could not reply either: "
                         f"{md(answer.b1_fallback_error)}")
        calculated = v["calculation"] is not None and v["calculation"].get("status") == "ok"
        with st.expander("View calculation and evidence" if calculated else
                         "View evidence" if v["state"] == "answer" else "How this was searched"):
            details(app, document, turn, v, answer)
        if ss.research:
            with st.expander("Technical details"):
                st.caption(" · ".join(meta_line(app, turn, v, answer)))
                research_panel(app, document, turn, v, answer)


def render_answer(app: B1App, document: Document, turn: dict[str, Any], v: dict[str, Any],
                  answer: AppAnswer | AgentAnswer, key: str = "") -> None:
    state = v["state"]
    marks = located_quotes(v, document)
    if state == "placeholder":
        st.info("**Offline mode: no answer generated.** These are the pages VisualDoc would read for this question.")
        pages, label = v["pages_read"], "Pages it would read"
    elif state == "error":
        error = str(v["error"] or "")
        if error.startswith("cancelled"):
            st.warning("Stopped before an answer was ready.")
        elif error.startswith("deadline"):
            st.error(f"No answer within the {AgentLimits().max_seconds:.0f}-second limit. Try a narrower question.")
        else:
            st.error(f"No reliable answer: the result did not pass our checks ({md(error)}).")
        pages, label = v["pages_read"], "Pages read"
    elif state == "abstain":
        st.markdown("I couldn't find this in the pages I read. The report may not include it, or the search may have "
                    "missed the right page.")
        if v["workflow"] == "b1":
            st.caption("Deep analysis searches more pages and may find it.")
        pages, label = v["pages_read"], "Pages read"
    else:
        reply = turn.get("reply") if not key else None
        if reply and reply.get("text"):
            st.markdown(reply_markdown(reply["text"]))
        else:
            st.markdown(md(v["text"]))
        if v["calculation"] is not None and v["calculation"].get("status") == "ok":
            with st.container(key=f"calc-{turn['id']}{key}"):
                calculation_summary(v["calculation"])
        pages, label = v["cited"], "Sources"

    pages = list(dict.fromkeys(pages))  # a reply may repeat a page; one button each
    if pages:
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.caption(label, width="content")
            for page in pages:
                exists = 1 <= page <= document.page_count
                unread = state != "placeholder" and page in v["invalid"]
                st.button(page_ref(app, document, page) + (" · not read" if unread and exists else ""),
                          key=f"cite-{turn['id']}{key}-{page}", on_click=focus_viewer, args=(document, page, marks),
                          disabled=not exists, icon=":material/ink_highlighter:" if page in marks else None,
                          type="primary" if showing(document, page) else "secondary", width="content")
    for warning in v["warnings"] if state != "placeholder" else []:
        st.caption(f":orange[⚠ {md(warning)}]")
    if state == "answer" and v["evidence"] and not any(s is not None and s >= v["threshold"] for _, _, s in v["evidence"]):
        st.caption(":orange[⚠ The supporting quote was not found word for word on the page. Check the source.]")


def calculation_summary(calc: dict[str, Any]) -> None:
    """The figures used, with their period, then the arithmetic on them. All from the calculator's record."""
    lines = [f"{md(o['label'])} ({md(o['period'])}): **{md(amount(o['value'], o['unit'], o['scale']))}**"
             for o in calc.get("operands", [])]
    lines.append(f"{md(calc_expression(calc))} = **{md(calc_value(calc))}**")
    st.markdown("  \n".join(lines))


def meta_line(app: B1App, turn: dict[str, Any], v: dict[str, Any], answer: AppAnswer | AgentAnswer) -> list[str]:
    parts = [WORKFLOWS[v["workflow"]]]
    if v["workflow"] == "agent":
        parts.append(f"{v['calls']} model call{'s' if v['calls'] != 1 else ''}")
    parts.append(f"{turn['elapsed']:.1f} s")
    if answer.offline:
        parts.append("no cost (offline)")
    elif turn["charged"] == 0:
        parts.append("cached reply, no charge")
    else:
        parts.append(f"{usd(turn['charged'])} charged (upper bound)")
    return parts


def details(app: B1App, document: Document, turn: dict[str, Any], v: dict[str, Any],
            answer: AppAnswer | AgentAnswer) -> None:
    """The quotes, the calculation's sources and how the pages were found, in plain sentences."""
    if v["state"] in ("answer", "error") and v["evidence"]:
        lines = []
        for page, quote, score in v["evidence"][:4]:
            found = score is not None and score >= v["threshold"]
            status = "found on the page" if found else ":orange[not found word for word on the page]"
            lines.append(f"> “{md(' '.join(quote.split())[:400])}”  \n> {page_ref(app, document, page)} · {status}")
        st.markdown("\n\n".join(lines))
    calc = v["calculation"]
    if calc is not None and calc.get("status") == "ok":
        st.dataframe([{"Figure": o["label"], "Value": amount(o["value"], o["unit"], o["scale"]), "Period": o["period"],
                       "Page": o["page"]} for o in calc["operands"]], hide_index=True, width="stretch")
        st.caption(calculation_note(calc))
    if turn.get("standalone") and turn["standalone"] != turn["question"]:
        st.markdown(f"Question searched: *{md(turn['standalone'])}*")
    read = ", ".join(map(str, v["pages_read"])) or "none"
    how = "visual search" if v["retriever"] == "visual" else "keyword search"
    st.caption(f"Pages read: {read}, found by {how}.")
    problems = (turn.get("reply") or {}).get("problems")
    if problems:
        st.caption("This is the answer as read from the page. A reworded version did not pass our checks: "
                   + md("; ".join(problems)) + ".")
    if (turn.get("reply") or {}).get("failed"):
        st.caption(f"This is the answer as read from the page. It could not be reworded: {md(turn['reply']['failed'])}")
    if v["state"] == "answer":
        st.caption("Quotes are checked against the page. This does not prove the answer is right, so confirm the "
                   "figure, unit and period on the page.")


def calculation_note(calc: dict[str, Any]) -> str:
    """Who chose the formula, and what is left for the user to check."""
    if calc.get("definition"):
        return f"Formula: {md(calc['definition'])} The arithmetic was done by a calculator, not by the model."
    return ("The model chose this formula and a calculator did the arithmetic. Check that the formula and figures "
            "match what you want to measure.")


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


# --- technical details -------------------------------------------------------------------------------------


def research_panel(app: B1App, document: Document, turn: dict[str, Any], v: dict[str, Any],
                   answer: AppAnswer | AgentAnswer) -> None:
    if isinstance(answer, AgentAnswer):
        st.markdown("\n".join(f"{step.call}. {md(step_summary(step))}" for step in answer.result.steps) or "No step.")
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
        st.json({"turn": {k: turn[k] for k in ("question", "standalone", "reply", "charged")},
                 "answer": answer.to_dict()}, expanded=False)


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
        {"item": "charged for the whole turn (upper bound, USD)", "value": turn["charged"]},
        {"item": "charged for the reader (upper bound, USD)", "value": answer.charged_usd},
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
    rows.append({"item": "conversation layer", "value": conversation.CONVERSATION_VERSION if turn.get("reply")
                 or turn.get("standalone") != turn.get("question") else "not used"})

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

    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.button("", icon=":material/chevron_left:", key="view_prev", on_click=_step_page, args=(-1, count),
                  disabled=page <= 1, help="Previous page", type="tertiary")
        st.number_input("Page", min_value=1, max_value=count, step=1, key="view_page", width=64,
                        label_visibility="collapsed")
        st.caption(f"of {count}", width="content")
        st.button("", icon=":material/chevron_right:", key="view_next", on_click=_step_page, args=(1, count),
                  disabled=page >= count, help="Next page", type="tertiary")
        st.space("stretch")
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
            st.caption(f"Page {ss.view_page} will appear when the document has finished processing.")
            st.button("Show the page", key="view_retry", icon=":material/refresh:")
        else:
            st.image(image, width="stretch")
            if recentre and rects and zoom == 1:  # bring the highlight into view when the page is taller than the pane
                top = min(r[1] for r in rects) / page_size(lock, path, document.sha256, ss.view_page)[1]
                st.html(f"<script>/* {uuid.uuid4().hex} */ setTimeout(() => {{const pane = document.querySelector("
                        f"'.st-key-page_pane'); const page = pane && pane.querySelector('img'); if (page) pane.scrollTo("
                        f"{{top: page.offsetHeight * {top:.4f} - pane.clientHeight / 3, behavior: 'smooth'}});}}, 250)"
                        "</script>", unsafe_allow_javascript=True)
    if zoom > 1:
        left, right = st.columns(2)
        left.slider("Horizontal position", 0, 100, key="view_x", format="%d%%")
        right.slider("Vertical position", 0, 100, key="view_y", format="%d%%")
    if busy:
        return
    try:
        note_caption(app, document, count, marks, rects)
    except PdfBusy:
        pass


def note_caption(app: B1App, document: Document, count: int, marks: list[str], rects: tuple) -> None:
    ss = st.session_state
    note = f"{page_ref(app, document, ss.view_page)} of {count}"
    if ss.view_page in document.ocr_pages:
        note += " · scanned page, evidence cannot be highlighted" if marks else " · scanned page"
    elif rects:
        note += " · evidence highlighted"
    elif marks:
        note += " · the evidence is on this page, but its exact position was not found"
    st.caption(note)


# --- page ------------------------------------------------------------------------------------------


VIEW_DEFAULTS = (("view_sha", None), ("view_page", 1), ("view_zoom", "Fit"), ("view_x", 50), ("view_y", 0),
                 ("view_marks", {}))


def init_state() -> None:
    ss = st.session_state
    for key, value in (("threads", {}), ("workflow", "b1"), ("research", False), ("selected", None),
                       ("chat_mode", os.environ.get("VISUALDOC_CHAT", "1") != "0"), ("viewer_open", True),
                       *VIEW_DEFAULTS):
        ss.setdefault(key, value)


def main() -> None:
    st.set_page_config(page_title="VisualDoc", page_icon=":material/plagiarism:", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    app = current_app()
    samples = available_samples()
    ss = st.session_state
    if ss.selected is None and samples:
        ss.selected = ("sample", next(iter(samples)))
    sidebar(app, samples)
    document = current_document(app, samples)
    settings(app, document)
    if document is None:
        st.markdown("#### VisualDoc")
        st.markdown("Ask questions about a financial report and check each answer on the page it came from.")
        st.caption("Choose or upload a PDF in the left panel to start.")
        return
    kind, ref = ss.selected
    title = sample_title(ref) if kind == "sample" else document.name
    suggestions = samples[ref][1] if kind == "sample" else []
    if ss.view_sha != document.sha256:  # another document: its own conversation, and the viewer starts over
        ss.view_sha, ss.view_page, ss.view_marks, ss.view_x, ss.view_y = document.sha256, 1, {}, 50, 0
        ss.pop("pending", None)
        ss.pop("compare_request", None)
        thread = ss.threads.get(document.sha256) or []
        if thread:
            focus_turn(document, thread[-1])
    finish_job(document)  # before the viewer's widgets exist: the answer moves the viewer to its source page
    if ss.viewer_open:
        chat, view = st.columns([1.05, 1], gap="large")
        with view:  # first, so the page stays readable while the conversation waits for an answer
            viewer(app, document)
        with chat:
            conversation_pane(app, document, title, suggestions)
    else:
        conversation_pane(app, document, title, suggestions)


if __name__ == "__main__":
    main()
