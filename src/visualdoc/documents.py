"""PDF processing for the application: page text for retrieval, page images for the reader.

The text policy is notebook 00's, the one behind every frozen result (E0 text
conditions, BM25 Recall@5 0.689, E3 page texts):

- take the native text layer (``get_text("text", sort=True)``);
- if it has fewer than 30 whitespace-separated words, replace it with a
  full-page Tesseract OCR at 150 dpi (PyMuPDF's built-in engine, model in
  ``resources/tessdata``).

``visualdoc.parsing`` holds an older, different policy (NATIVE / OCR / HYBRID /
REVIEW routing by image coverage, OCR at 200 dpi). It is kept unchanged as
reference, but it is not used here: on the benchmark's vector-outlined
document (``bdf54dxa.pdf``) it routes 53 of 54 pages to REVIEW and returns no
text, while this policy recovers a median of 158 words per page.

Images are rendered at the resolution adopted by E1 and retained by E2 and E3:
the whole page fitted in a 768 x 1536 px box (short x long side), opaque RGB PNG.
"""

import hashlib
import inspect
import json
import multiprocessing
import os
import re
import threading
import uuid
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral
from pathlib import Path
from typing import Any

import pymupdf

OCR_MIN_NATIVE_WORDS = 30
OCR_DPI = 150
OCR_LANGUAGE = "eng"
IMAGE_SHORT_SIDE_PX = 768
IMAGE_LONG_SIDE_PX = 1536
DEFAULT_TESSDATA_DIR = Path(__file__).resolve().parents[2] / "resources" / "tessdata"


@dataclass(frozen=True)
class PageText:
    """The text the pipeline uses for one page, and where it came from."""

    page: int  # 1-based physical page number
    text: str
    native_words: int
    ocr_used: bool


@dataclass(frozen=True)
class DocumentProfile:
    """Content identity and native-text readiness, computed without OCR or rendering."""

    sha256: str
    page_count: int
    native_words_per_page: tuple[int, ...]
    born_digital: bool


def sha256_file(path: str | Path) -> str:
    """Content key used by caches; changing the path alone does not change identity."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_document(path: str | Path, *, min_native_words: int = OCR_MIN_NATIVE_WORDS) -> DocumentProfile:
    """Record native words/page; born-digital means every page clears the OCR threshold."""
    if min_native_words < 0:
        raise ValueError("min_native_words cannot be negative")
    with open_pdf(path) as document:
        words = tuple(len(page.get_text("text", sort=True).split()) for page in document)
    return DocumentProfile(sha256_file(path), len(words), words, bool(words) and all(n >= min_native_words for n in words))


def open_pdf(path: str | Path) -> pymupdf.Document:
    """Open a PDF with clear errors for a missing, unreadable or encrypted file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")
    try:
        document = pymupdf.open(path)
    except Exception as error:  # PyMuPDF raises its own error types for corrupt files
        raise ValueError(f"cannot open {path.name} as a PDF: {error}") from error
    if not document.is_pdf:
        document.close()
        raise ValueError(f"{path.name} is not a PDF")
    if document.needs_pass:
        document.close()
        raise ValueError(f"{path.name} is encrypted; decrypt it first")
    return document


def get_page(document: pymupdf.Document, page_number: int) -> pymupdf.Page:
    """Return the page with this 1-based number.

    ``document[-1]`` is valid Python and silently returns the last page, so 0,
    negative and out-of-range numbers are rejected explicitly.
    """
    if isinstance(page_number, bool) or not isinstance(page_number, Integral) or not 1 <= page_number <= document.page_count:
        raise IndexError(f"page {page_number!r} is not a 1-based page number of a {document.page_count}-page PDF")
    return document[int(page_number) - 1]


# v1.3.0, condition C6: a text layer drawn with a font that has no Unicode map comes out as symbol soup
# ('$ "#( & .<=G ...) although it has many "words"; such a page is read by OCR like an image-only page. Signal: the
# share of characters that prose, tables and mathematics rarely use (# & ! @, control and private-use characters).
# Calibrated on 2,591 non-test pages (project documents incl. math slides, MMLongBench-Doc development documents,
# independent and development filings, TAT-DQA dev): the one affected filing (Five Below) has 78/80 pages above 0.02;
# no other page exceeds 0.013. (A wider set including = + < > ^ { } | flagged math slides: rejected.)
GARBLED_MIN_RATIO = 0.02
_RARE_CHARACTERS = frozenset("#&!@")


def text_layer_garbled(text: str) -> bool:
    """True when more than 2 % of a page's non-space characters are ones real text almost never uses."""
    chars = [c for c in text if not c.isspace()]
    if len(chars) < 200:
        return False
    rare = sum(1 for c in chars if c in _RARE_CHARACTERS or ord(c) < 32 or 0xE000 <= ord(c) <= 0xF8FF)
    return rare / len(chars) > GARBLED_MIN_RATIO


def page_text(
    page: pymupdf.Page,
    *,
    ocr_min_native_words: int = OCR_MIN_NATIVE_WORDS,
    ocr_dpi: int = OCR_DPI,
    tessdata: str | Path | None = None,
    ocr_garbled: bool = True,
) -> PageText:
    """Native text, or full-page OCR when the native layer has too few words or (v1.3.0) is garbled."""
    native = page.get_text("text", sort=True)
    native_words = len(native.split())
    if native_words >= ocr_min_native_words and not (ocr_garbled and text_layer_garbled(native)):
        return PageText(page.number + 1, native, native_words, ocr_used=False)

    tessdata_dir = DEFAULT_TESSDATA_DIR if tessdata is None else Path(tessdata)
    model = tessdata_dir / f"{OCR_LANGUAGE}.traineddata"
    if not model.is_file():
        raise FileNotFoundError(f"OCR model not found: {model} (page {page.number + 1} has {native_words} native words and needs OCR)")
    ocr_page = page.get_textpage_ocr(language=OCR_LANGUAGE, dpi=ocr_dpi, full=True, tessdata=str(tessdata_dir))
    return PageText(page.number + 1, page.get_text("text", textpage=ocr_page, sort=True), native_words, ocr_used=True)


def extract_pages(path: str | Path, **options) -> list[PageText]:
    """Text of every page of a PDF, in page order (see ``page_text`` for the options)."""
    with open_pdf(path) as document:
        return [page_text(page, **options) for page in document]


def render_page_png(
    page: pymupdf.Page,
    short_side_px: int = IMAGE_SHORT_SIDE_PX,
    long_side_px: int = IMAGE_LONG_SIDE_PX,
) -> bytes:
    """Render the whole page (crop box, rotation applied) as a PNG fitted in the box."""
    if short_side_px <= 0 or long_side_px < short_side_px:
        raise ValueError("need 0 < short_side_px <= long_side_px")
    width, height = page.rect.width, page.rect.height
    zoom = min(short_side_px / min(width, height), long_side_px / max(width, height))
    return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False).tobytes("png")


def render_pages(path: str | Path, page_numbers: list[int], **options) -> dict[int, bytes]:
    """PNG bytes of the requested 1-based pages (see ``render_page_png`` for the options)."""
    with open_pdf(path) as document:
        return {number: render_page_png(get_page(document, number), **options) for number in page_numbers}


# --- fiscal-period definitions (v1.3.0, condition C5) ------------------------------------------------------------
#
# Filings name fiscal years differently: Macy's, Gap or Torrid call the year ended February 1, 2025 "2024", Signet
# calls it "Fiscal 2025"; statement columns are often headed by period-end dates or their years. A question naming a
# fiscal year can only be mapped to a column with the filing's own definition, usually printed on another page
# (cover, MD&A, notes) that retrieval rarely shows the reader. These sentences are found deterministically and given
# to the reader verbatim, with their pages; a document without such a sentence is unchanged.

_MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
_DATE = rf"{_MONTH}\s+\d{{1,2}},?\s+(?:19|20)\d{{2}}"
_LABEL = (r"(?:\bfiscal(?:\s+year)?\s+(?:19|20)\d{2}\b|\bFY\s?(?:19|20)?\d{2}\b"
          r"|[“\"](?:fiscal\s+(?:year\s+)?)?(?:19|20)\d{2}[,]?[”\"])")
_CUE = (r"(?:\brefer(?:s|red)?\s+to\b|\brepresent(?:s|ed)?\b|\breferences\s+to\b|\bmeans?\b|\bdesignated\b"
        r"|\bconsist(?:s|ed)?\s+of\b|\bis\s+the\b|\bare\s+the\b)")
_PERIOD = rf"(?:\b(?:ended|ending|end|to|through)\b[^.;]{{0,40}}?{_DATE})"  # "ended <date>", "from <date> to <date>"
_CROSS_REFERENCE = re.compile(r"\brefer(?:s|red)?\s+to\s+(?:Item|Part|Note|our\s+(?:Annual|Quarterly)|the\s+(?:Annual|Quarterly)|"
                              r"Form|Exhibit|Section|page)\b", re.I)


def _sentences(text: str) -> list[str]:
    flat = " ".join(text.split())
    return [s.strip() for s in re.split(r"(?<=[a-z0-9)”\"])\.\s+(?=[A-Z“\"(])", flat) if s.strip()]


def is_fiscal_definition(sentence: str) -> bool:
    """A sentence linking fiscal-year labels to period dates (at most 90 words, not a cross-reference):
    "<label> ... refer to / represent / are references to ... ended <date>", "<date> (<label>)", or a fiscal-period
    table flattened into text ("fiscal ... 2024 February 1, 2025 ... 2023 February 3, 2024")."""
    if len(sentence.split()) > 90 or _CROSS_REFERENCE.search(sentence):
        return False
    if re.search(r"\bfiscal\b", sentence, re.I) and len(re.findall(rf"(?<!\d)(?:19|20)\d{{2}}\s+{_DATE}", sentence)) >= 2:
        return True  # a small table: "Fiscal Year Ended ... 2024 February 1, 2025 52  2023 February 3, 2024 53"
    if not re.search(_LABEL, sentence, re.I) or not re.search(_DATE, sentence):
        return False
    return bool(re.search(rf"{_DATE}\s*\(\s*{_LABEL}", sentence, re.I)
                or re.search(rf"{_LABEL}.{{0,200}}?{_CUE}.{{0,160}}?{_PERIOD}", sentence, re.I))


def fiscal_period_definitions(page_texts: dict[int, str], limit: int = 3) -> list[tuple[int, str]]:
    """Up to ``limit`` (3) defining sentences [(page, sentence)], those naming the most dates first, then by page."""
    found, seen = [], set()
    for page in sorted(page_texts):
        for sentence in _sentences(page_texts[page] or ""):
            if sentence not in seen and is_fiscal_definition(sentence):
                seen.add(sentence)
                found.append((page, sentence))
    found.sort(key=lambda item: (-len(re.findall(_DATE, item[1])), item[0]))
    return found[:limit]


def fiscal_period_note(definitions: list[tuple[int, str]]) -> str | None:
    """The reader's note: the document's own definitions, quoted with their pages, and how to use them."""
    if not definitions:
        return None
    quoted = "\n".join(f'- p. {page}: "{sentence}"' for page, sentence in definitions)
    return ("How this document names its fiscal years (quoted from the document):\n" + quoted + "\n"
            "When the question names a fiscal year, use these definitions to find the column for that period: column "
            "headers may show period-end dates, whose year can differ from the fiscal year's name.")


# --- page-text store and page-parallel OCR (v1.3.1, performance conditions P5 and P6; text unchanged) --------------
#
# P5. The page texts of a document are stored on disk, like the visual index, so that reopening a document after a
# restart reads them instead of repeating the native pass and the OCR (Five Below: 326 s of OCR). A stored entry is
# reused only when its identity matches exactly: the PDF's SHA-256 (content, never its name or path), and the text
# policy (thresholds, OCR language and dpi, the Tesseract model's SHA-256, the source of ``page_text`` and
# ``text_layer_garbled``, the PyMuPDF and MuPDF versions, which bundle Tesseract). Anything else (absent, unreadable,
# truncated, another key, a checksum mismatch) is a miss: the text is extracted again and the entry rewritten
# atomically. A document's text is only ever found under its own SHA-256, so two different PDFs never share an entry.
#
# P6. Pages that need OCR are read by up to ``workers`` independent processes (spawned, not forked: the application
# runs threads), each calling the unchanged ``page_text`` on its own copy of the PDF. MuPDF's bundled Tesseract does
# not use OpenMP, so a worker uses one core. Results are put back in page order; the text is the sequential text.


TEXT_STORE_FORMAT = "visualdoc-page-text-v1"
OCR_MAX_WORKERS = 4  # conservative: below the Datalab's 8-core quota, leaving room for the server and the encoder
_SHA256 = re.compile(r"[0-9a-f]{64}")


@lru_cache(maxsize=4)
def _file_sha256_cached(path: str, size: int, mtime_ns: int) -> str:
    return sha256_file(path)


def text_policy(tessdata: str | Path | None = None) -> dict[str, str]:
    """Everything the page text depends on besides the PDF's bytes; a change in any field is a cache miss."""
    tessdata_dir = DEFAULT_TESSDATA_DIR if tessdata is None else Path(tessdata)
    model = tessdata_dir / f"{OCR_LANGUAGE}.traineddata"
    stat = model.stat() if model.is_file() else None
    code = inspect.getsource(page_text) + inspect.getsource(text_layer_garbled)
    return {
        "format": TEXT_STORE_FORMAT,
        "native": 'page.get_text("text", sort=True)',
        "ocr_min_native_words": str(OCR_MIN_NATIVE_WORDS),
        "ocr_dpi": str(OCR_DPI),
        "ocr_language": OCR_LANGUAGE,
        "tessdata_sha256": _file_sha256_cached(str(model), stat.st_size, stat.st_mtime_ns) if stat else "absent",
        "garbled_min_ratio": repr(GARBLED_MIN_RATIO),
        "garbled_characters": "".join(sorted(_RARE_CHARACTERS)) + " + control + private-use",
        "policy_code_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "pymupdf": str(pymupdf.VersionBind),
        "mupdf": str(pymupdf.VersionFitz),
    }


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def _atomic_write(path: Path, data: bytes) -> None:
    """Temporary file beside the target (unique per process and thread), fsync, then rename over the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(temporary, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class PageTextStore:
    """Page texts on disk: ``<root>/policy-<16 hex>/<pdf sha256>.json``, one file per document and text policy."""

    def __init__(self, root: str | Path, *, tessdata: str | Path | None = None):
        self.root = Path(root)
        self.policy = text_policy(tessdata)
        self.policy_id = hashlib.sha256(_canonical(self.policy)).hexdigest()[:16]

    def path(self, pdf_sha256: str) -> Path:
        if not isinstance(pdf_sha256, str) or not _SHA256.fullmatch(pdf_sha256):
            raise ValueError("a page-text key is the PDF's 64-hex SHA-256")
        return self.root / f"policy-{self.policy_id}" / f"{pdf_sha256}.json"

    def save(self, pdf_sha256: str, pages: list[PageText]) -> Path:
        """Store every page 1..N of one document, atomically, with its full key and a checksum inside the file."""
        if not pages or [p.page for p in pages] != list(range(1, len(pages) + 1)):
            raise ValueError("pages must be numbered 1..N in order")
        body = [{"page": p.page, "text": p.text, "native_words": p.native_words, "ocr_used": p.ocr_used} for p in pages]
        record = {"pdf_sha256": pdf_sha256, "policy": self.policy, "page_count": len(pages), "pages": body,
                  "pages_sha256": hashlib.sha256(_canonical(body)).hexdigest()}
        path = self.path(pdf_sha256)
        _atomic_write(path, _canonical(record))
        return path

    def load(self, pdf_sha256: str, page_count: int) -> tuple[list[PageText] | None, str]:
        """(pages, "hit"), or (None, "miss" / "invalid: <why>"). An invalid entry is never used, only replaced."""
        path = self.path(pdf_sha256)
        if not path.is_file():
            return None, "miss"
        try:
            record = json.loads(path.read_bytes())
            if record.get("pdf_sha256") != pdf_sha256:
                return None, "invalid: stored for another document"
            if record.get("policy") != self.policy:
                return None, "invalid: stored under another text policy"
            body = record["pages"]
            if hashlib.sha256(_canonical(body)).hexdigest() != record.get("pages_sha256"):
                return None, "invalid: checksum mismatch"
            if record.get("page_count") != page_count or len(body) != page_count:
                return None, f"invalid: {record.get('page_count')} pages stored, the PDF has {page_count}"
            pages = []
            for number, item in enumerate(body, start=1):
                if (item["page"] != number or not isinstance(item["text"], str) or type(item["native_words"]) is not int
                        or type(item["ocr_used"]) is not bool):
                    return None, f"invalid: malformed page {number}"
                pages.append(PageText(number, item["text"], item["native_words"], item["ocr_used"]))
            return pages, "hit"
        except (OSError, ValueError, KeyError, TypeError) as error:  # unreadable, truncated or not JSON
            return None, f"invalid: {type(error).__name__}"


def _ocr_worker(path: str, number: int, tessdata: str | None) -> PageText:
    with open_pdf(path) as document:
        return page_text(get_page(document, number), tessdata=tessdata)


def ocr_page_texts(path: str | Path, pages: list[int], *, workers: int = 1,
                   tessdata: str | Path | None = None) -> tuple[dict[int, PageText], int]:
    """``page_text`` (the frozen policy, OCR included) for ``pages``, by up to ``workers`` processes.

    Returns ({page: PageText}, workers used). One worker, or a single page, runs in this process. If the pool
    breaks (a worker killed, e.g. out of memory), the pages are read again sequentially: same text, more time.
    """
    pages = sorted(set(pages))
    workers = max(1, min(int(workers), len(pages)))
    tessdata_arg = None if tessdata is None else str(tessdata)
    if workers > 1:
        try:
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                results = list(pool.map(_ocr_worker, [str(path)] * len(pages), pages, [tessdata_arg] * len(pages)))
            return {item.page: item for item in results}, workers
        except BrokenProcessPool:
            pass
    with open_pdf(path) as document:
        return {number: page_text(get_page(document, number), tessdata=tessdata) for number in pages}, 1
