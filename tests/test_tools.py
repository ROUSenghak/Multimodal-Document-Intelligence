"""Region zoom and page text: rendered from the PDF, rotation-aware, bounded, and usable on scanned pages."""

import io

import numpy as np
import pymupdf
import pytest
from PIL import Image

from conftest import LOCAL_DOCUMENTS
from visualdoc.documents import extract_pages, render_pages
from visualdoc.tools import (
    MAX_ZOOM_FACTOR,
    MAX_ZOOM_LONG_SIDE_PX,
    ToolInputError,
    page_text_result,
    parse_box,
    zoom_region,
)


def ink(png: bytes) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(png)).convert("L")) < 128


@pytest.fixture
def marked_pdf(tmp_path):
    """Page 1: a mark at the top left and another at the bottom right. Page 2: the same page rotated by 90 degrees."""
    document = pymupdf.open()
    for rotation in (0, 90):
        page = document.new_page(width=612, height=792)
        page.insert_text((50, 100), "TOPLEFT 123", fontsize=20)
        page.insert_text((400, 700), "BOTTOMRIGHT 999", fontsize=20)
        page.set_rotation(rotation)
    path = tmp_path / "marks.pdf"
    document.save(path)
    document.close()
    return path


@pytest.mark.parametrize("box, message", [
    ([0, 0, 1], "4 numbers"), ("0,0,1,1", "4 numbers"), ([0, 0, float("nan"), 1], "finite"),
    ([0, 0, True, 1], "finite"), ([0.5, 0, 0.4, 1], "x0 < x1"), ([0, 0, 0.02, 1], "too small"),
    ([2, 2, 3, 3], "x0 < x1"),
])
def test_invalid_boxes_are_refused_with_a_message_for_the_model(box, message):
    with pytest.raises(ToolInputError, match=message):
        parse_box(box)


def test_boxes_are_clamped_to_the_page():
    assert parse_box([-0.2, -1, 0.5, 1.7]) == (0.0, 0.0, 0.5, 1.0)


def test_zoom_renders_the_region_from_the_pdf_at_a_higher_resolution(marked_pdf):
    page_image = Image.open(io.BytesIO(render_pages(marked_pdf, [1])[1]))
    zoom = zoom_region(marked_pdf, 1, [0, 0, 0.5, 0.5])
    assert zoom.dpi > zoom.page_image_dpi and 1 < zoom.zoom_factor <= MAX_ZOOM_FACTOR + 1e-9
    assert max(zoom.width, zoom.height) <= MAX_ZOOM_LONG_SIDE_PX
    # The crop of half the page is larger than half of the page image: it is re-rendered, not cut out and upscaled.
    assert zoom.width > page_image.width / 2 and zoom.height > page_image.height / 2
    assert ink(zoom.png).any()  # the top-left mark is in the top-left quarter
    assert not ink(zoom_region(marked_pdf, 1, [0, 0, 0.5, 0.05]).png).any()  # above the mark: blank
    assert ink(zoom_region(marked_pdf, 1, [0.5, 0.5, 1, 1]).png).any()  # the bottom-right mark
    described = zoom.describe()
    assert "png" not in described and described["sha256"] == zoom.sha256 and described["box"] == [0, 0, 0.5, 0.5]


def test_zoom_uses_the_displayed_frame_of_a_rotated_page(marked_pdf):
    """The model's coordinates refer to the image it saw; on a rotated page that is the rotated page."""
    full = ink(render_pages(marked_pdf, [2])[2])
    height, width = full.shape
    assert width > height  # the rotated page is shown in landscape
    ys, xs = np.nonzero(full)
    # Find a quadrant of the displayed page that holds ink, and one that does not; zoom must agree with the full render.
    for box in ([0, 0, 0.5, 0.5], [0.5, 0, 1, 0.5], [0, 0.5, 0.5, 1], [0.5, 0.5, 1, 1]):
        x0, y0, x1, y1 = box
        expected = full[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)].any()
        zoom = zoom_region(marked_pdf, 2, box)
        assert zoom.width > zoom.height  # a quarter of a landscape page is landscape
        assert ink(zoom.png).any() == expected, box


def test_zoom_refuses_pages_that_do_not_exist(marked_pdf):
    for page in (0, 3, -1):
        with pytest.raises(ToolInputError, match="1-based page number"):
            zoom_region(marked_pdf, page, [0, 0, 1, 1])


def test_zoom_and_text_work_on_a_scanned_page():
    """data/documents/scanned.pdf has image-only pages: zoom re-renders the scan, the text comes from OCR."""
    path = LOCAL_DOCUMENTS / "scanned.pdf"
    zoom = zoom_region(path, 2, [0.1, 0.1, 0.9, 0.5])
    assert zoom.dpi > zoom.page_image_dpi and ink(zoom.png).mean() > 0.001  # not blank
    page = extract_pages(path)[1]
    assert page.ocr_used
    result = page_text_result(2, page.text, ocr_used=True)
    assert result.source == "ocr" and "OCR" in result.tool_text() and "check important numbers" in result.tool_text()


def test_page_text_is_truncated_with_a_note():
    text = "word " * 3000
    result = page_text_result(7, text, ocr_used=False, max_chars=100)
    assert result.truncated and len(result.text) == 100 and result.characters == len(text) and result.words == 3000
    assert "Only the first 100 of 15,000 characters" in result.tool_text() and "text layer" in result.tool_text()
    assert not page_text_result(7, "short", ocr_used=False).truncated
    assert "(no text found on this page)" in page_text_result(1, "  ", ocr_used=True).tool_text()
    with pytest.raises(ValueError):
        page_text_result(1, "x", ocr_used=False, max_chars=0)
