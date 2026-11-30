"""Page tools for the agent that read the original PDF: region zoom and page text.

``zoom_region`` renders a part of a page **from the PDF itself** at a higher resolution
than the 768-px page image the reader saw. It is not an upscale of that image, so small
print in a dense financial table becomes legible, and a scanned page is re-rendered
from its embedded image at full resolution.

Coordinates are normalised to the page image the model saw: (0, 0) is its top-left
corner and (1, 1) its bottom-right corner. The model reasons about the picture it was
shown, so it never needs PDF points. Rotated pages are handled: the box is mapped from
the displayed (rotated) page to the PDF's unrotated coordinates before rendering.

``page_text_result`` formats the text the frozen pipeline already uses for a page:
the native text layer, or Tesseract OCR when the native layer has fewer than 30 words
(``documents.page_text``). OCR text is labelled as possibly erroneous.

Neither tool calls a model or the network.
"""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

from .documents import IMAGE_LONG_SIDE_PX, IMAGE_SHORT_SIDE_PX, get_page, open_pdf

MIN_BOX_SIDE = 0.05  # a region must cover at least 5 % of the page's width and of its height
MAX_ZOOM_LONG_SIDE_PX = 1536  # the crop's long side; the same bound as the page images
MAX_ZOOM_FACTOR = 4.0  # at most 4x the page image's resolution
MAX_TEXT_CHARS = 6000  # about 1,500 tokens of English per extract_text call


class ToolInputError(ValueError):
    """A tool argument the model supplied is invalid; the message is shown to the model."""


@dataclass(frozen=True)
class ZoomResult:
    page: int
    box: tuple[float, float, float, float]  # the normalised box actually rendered (after clamping)
    png: bytes
    width: int
    height: int
    dpi: float  # effective resolution of the crop
    page_image_dpi: float  # resolution of the 768-px page image the reader saw
    sha256: str

    @property
    def zoom_factor(self) -> float:
        return self.dpi / self.page_image_dpi

    def describe(self) -> dict[str, Any]:
        """Everything but the image bytes: safe for traces and logs."""
        return {"page": self.page, "box": [round(v, 4) for v in self.box], "width": self.width, "height": self.height,
                "dpi": round(self.dpi, 1), "page_image_dpi": round(self.page_image_dpi, 1),
                "zoom_factor": round(self.zoom_factor, 2), "sha256": self.sha256}


def parse_box(box: Any) -> tuple[float, float, float, float]:
    """Validate a normalised [x0, y0, x1, y1] box, clamp it to the page and enforce the minimum size."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ToolInputError("box must be a list of 4 numbers [x0, y0, x1, y1] between 0 and 1")
    values = []
    for value in box:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ToolInputError("box must contain 4 finite numbers between 0 and 1")
        values.append(min(1.0, max(0.0, float(value))))
    x0, y0, x1, y1 = values
    if x1 <= x0 or y1 <= y0:
        raise ToolInputError("box must satisfy x0 < x1 and y0 < y1 (top-left corner, then bottom-right corner)")
    if x1 - x0 < MIN_BOX_SIDE or y1 - y0 < MIN_BOX_SIDE:
        raise ToolInputError(f"the region is too small: each side must cover at least {MIN_BOX_SIDE:.0%} of the page")
    return x0, y0, x1, y1


def page_image_zoom(page: pymupdf.Page) -> float:
    """The scale of the reader's page image (documents.render_page_png): 768 px short side, 1,536 px long side at most."""
    width, height = page.rect.width, page.rect.height
    return min(IMAGE_SHORT_SIDE_PX / min(width, height), IMAGE_LONG_SIDE_PX / max(width, height))


def zoom_region(pdf_path: str | Path, page_number: int, box: Any) -> ZoomResult:
    """Render the normalised ``box`` of a page from the PDF, at up to 4x the page image's resolution."""
    x0, y0, x1, y1 = parse_box(box)
    with open_pdf(pdf_path) as document:
        try:
            page = get_page(document, page_number)
        except IndexError as error:
            raise ToolInputError(str(error)) from error
        shown = page.rect  # the displayed page: rotation applied, origin at (0, 0)
        region = pymupdf.Rect(shown.x0 + x0 * shown.width, shown.y0 + y0 * shown.height,
                              shown.x0 + x1 * shown.width, shown.y0 + y1 * shown.height)
        base = page_image_zoom(page)
        zoom = min(MAX_ZOOM_FACTOR * base, MAX_ZOOM_LONG_SIDE_PX / max(region.width, region.height))
        zoom = max(zoom, base)  # never below the page image's own resolution
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=region, alpha=False)  # clip is in displayed coordinates
        png = pixmap.tobytes("png")
        return ZoomResult(page_number, (x0, y0, x1, y1), png, pixmap.width, pixmap.height,
                          72.0 * zoom, 72.0 * base, hashlib.sha256(png).hexdigest())


@dataclass(frozen=True)
class PageTextResult:
    page: int
    text: str  # possibly truncated
    source: str  # "native" or "ocr"
    words: int
    characters: int  # of the full text
    truncated: bool

    def tool_text(self) -> str:
        """What the model reads as the tool result."""
        if self.source == "ocr":
            head = (f"Text of page {self.page} from OCR (Tesseract; the page has no usable text layer). "
                    "OCR can misread digits and table layout: check important numbers against the page image.")
        else:
            head = f"Text of page {self.page} from the PDF's text layer."
        note = (f" Only the first {len(self.text):,} of {self.characters:,} characters are shown."
                if self.truncated else "")
        body = self.text.strip() or "(no text found on this page)"
        return f"{head}{note}\n---\n{body}\n---"

    def describe(self) -> dict[str, Any]:
        return {"page": self.page, "source": self.source, "words": self.words, "characters": self.characters,
                "truncated": self.truncated}


def page_text_result(page: int, text: str, *, ocr_used: bool, max_chars: int = MAX_TEXT_CHARS) -> PageTextResult:
    """Format one page's pipeline text (native or OCR) for the model, truncated to ``max_chars``."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    return PageTextResult(page, text[:max_chars], "ocr" if ocr_used else "native", len(text.split()), len(text),
                          len(text) > max_chars)
