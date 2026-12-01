"""v1.0.1 behaviour-preserving performance changes: same outputs as v1.0.0, less repeated work.

P2: the PDF text is read once per document (not once per question); P3: the GPU encoder lifecycle;
P4: the PDF lock is held only while PyMuPDF runs. Interface tests with offline readers and fake encoders.
"""
import dataclasses
import json
import threading
import time

import pymupdf
import pytest

from test_app import TOPICS, FakeEncoder, RecordingAPI, make_pdf
from visualdoc import app as app_module, pipeline
from visualdoc.app import B1App, OfflineB1Reader
from visualdoc.documents import extract_pages, inspect_document
from visualdoc.pipeline import answer_question_b1


@pytest.fixture
def pdf(tmp_path):
    return make_pdf(tmp_path / "report.pdf")


@pytest.fixture
def mixed_pdf(tmp_path):
    """Five born-digital pages and a blank page in the middle: the blank page goes through OCR."""
    path = make_pdf(tmp_path / "mixed.pdf")
    with pymupdf.open(path) as document:
        document.new_page(pno=2, width=612, height=792)
        document.save(tmp_path / "mixed6.pdf")
    return tmp_path / "mixed6.pdf"


def without_latency(result_dict):
    result_dict = json.loads(json.dumps(result_dict, default=str))
    for step in result_dict["trace"]:
        step.pop("latency_s")
    return result_dict


# --- P2: page text read once per document ------------------------------------------------------------------


def test_open_document_profile_and_page_text_equal_v1_0_0(tmp_path, mixed_pdf):
    app = B1App(data_dir=tmp_path / "data")
    document = app.open_document(mixed_pdf)
    profile = inspect_document(mixed_pdf)  # v1.0.0's profile
    assert (document.sha256, document.page_count, document.born_digital) == \
        (profile.sha256, profile.page_count, profile.born_digital)
    assert document.ocr_pages == (3,) == tuple(i + 1 for i, n in enumerate(profile.native_words_per_page) if n < 30)
    expected = {page.page: page.text for page in extract_pages(mixed_pdf)}  # v1.0.0's page text
    assert app.page_texts(document) == expected and list(app.page_texts(document)) == list(expected)


def test_page_text_without_open_document_cache_falls_back_to_full_extraction(tmp_path, mixed_pdf):
    first = B1App(data_dir=tmp_path / "a")
    document = first.open_document(mixed_pdf)
    other = B1App(data_dir=tmp_path / "b")  # a Document registered by another app instance
    assert other.page_texts(document) == {page.page: page.text for page in extract_pages(mixed_pdf)}


def test_b1_questions_do_not_extract_the_pdf_again(tmp_path, pdf, monkeypatch):
    app = B1App(data_dir=tmp_path / "data")
    reads = {"page_text": 0}
    original = app_module.page_text

    def counting(*args, **kwargs):
        reads["page_text"] += 1
        return original(*args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("the pipeline must use the app's cached page text")

    monkeypatch.setattr(app_module, "page_text", counting)
    monkeypatch.setattr(pipeline, "extract_pages", forbidden)
    document = app.open_document(pdf)
    for question in ("How much did revenue grow?", "Where did the factory open?", "How often did the board meet?"):
        app.ask(document, question)
    assert reads["page_text"] == len(TOPICS)  # one native pass at opening, none per question


def test_pipeline_with_supplied_page_text_gives_the_same_result(tmp_path, pdf):
    texts = {page.page: page.text for page in extract_pages(pdf)}
    question = "How much did revenue grow?"
    plain = answer_question_b1(pdf, question, OfflineB1Reader(texts))
    supplied = answer_question_b1(pdf, question, OfflineB1Reader(texts), page_texts=texts)
    assert without_latency(plain.to_dict()) == without_latency(supplied.to_dict())
    with pytest.raises(ValueError, match="every page"):
        answer_question_b1(pdf, question, OfflineB1Reader(texts), page_texts={1: texts[1], 3: texts[3]})
    with pytest.raises(ValueError, match="not both"):
        answer_question_b1(pdf, question, OfflineB1Reader(texts), page_texts=texts, tessdata=tmp_path)


def test_live_b1_requests_are_byte_identical_to_v1_0_0(tmp_path, pdf):
    """Same request fingerprints and grounding as the pipeline reading the PDF itself (v1.0.0's path)."""
    api = RecordingAPI()
    app = B1App(data_dir=tmp_path / "data", live=True, create=api)
    document = app.open_document(pdf)
    answer = app.ask(document, "How much did revenue grow?")
    reference = answer_question_b1(pdf, "How much did revenue grow?", RecordingAPI(),
                                   primary_retriever=app.visual_retriever(document), k=4)
    assert answer.result.request_fingerprint == reference.request_fingerprint
    assert answer.result.grounding == reference.grounding and answer.result.supplied_pages == reference.supplied_pages

