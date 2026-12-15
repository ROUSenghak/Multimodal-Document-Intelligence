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


# --- P3: GPU encoder lifecycle -----------------------------------------------------------------------------


def test_an_index_build_releases_the_query_model_and_queries_reload_it(tmp_path):
    """v1.0.0 kept the query model loaded during index builds: on the 5 GB MIG slice every build after a
    question ran out of memory. Orchestration check on the fake model (the real GPU run is notebook 12's
    lifecycle): the query model is freed before the passes, reloaded by the next query, same embeddings."""
    from test_visual_index import fake_colqwen2_parts
    from visualdoc.visual_index import ColQwen2Encoder

    _, Model, Processor, png = fake_colqwen2_parts()
    loads = []
    encoder = ColQwen2Encoder(work_dir=tmp_path / "work", device="cpu",
                              load_model=lambda: loads.append(1) or Model(), load_processor=Processor)
    before = encoder.encode_query("How much?")
    assert encoder._query_model is not None and len(loads) == 1
    pages = {1: png(1)[0], 2: png(2)[0]}
    first = encoder.encode_pages(pages)
    assert encoder._query_model is None and len(loads) == 3  # released, then the two passes
    after = encoder.encode_query("How much?")
    assert len(loads) == 4 and (after == before).all()  # reloaded on demand; identical embedding
    second = encoder.encode_pages(pages)  # document switching: build, ask, build again
    assert all((first[p] == second[p]).all() for p in pages)


def test_a_failed_index_build_leaves_the_encoder_usable(tmp_path):
    from test_visual_index import fake_colqwen2_parts
    from visualdoc.visual_index import ColQwen2Encoder

    _, Model, Processor, png = fake_colqwen2_parts()
    calls = []

    def load():
        calls.append(1)
        if len(calls) == 2:  # the first pass of the first build fails (e.g. out of memory)
            raise RuntimeError("CUDA out of memory (simulated)")
        return Model()

    encoder = ColQwen2Encoder(work_dir=tmp_path / "work", device="cpu", load_model=load, load_processor=Processor)
    encoder.encode_query("How much?")
    with pytest.raises(RuntimeError, match="out of memory"):
        encoder.encode_pages({1: png(1)[0]})
    assert encoder.encode_pages({1: png(1)[0]})[1].shape[1] > 0  # retried without a restart
    assert encoder.encode_query("How much?").shape[0] > 0


# --- P4: the PDF lock is held only while PyMuPDF runs ------------------------------------------------------


def test_the_pdf_lock_is_free_while_the_model_answers(tmp_path, pdf):
    """v1.0.0 held the app's PDF lock across the whole B1 question, model call included: every other PDF reader
    (viewer, index build, thumbnails) waited for the model. Now only the renders take it."""
    states = []

    def create(**request):
        probe = threading.Thread(target=lambda: states.append(app._pdf_lock.acquire(blocking=False)
                                                              and (app._pdf_lock.release() or True)))
        probe.start()
        probe.join()
        return RecordingAPI()(**request)

    app = B1App(data_dir=tmp_path / "data", live=True, create=create)
    document = app.open_document(pdf)
    app.ask(document, "How much did revenue grow?")
    assert states == [True]


def test_questions_are_still_answered_one_at_a_time(tmp_path, pdf):
    """The spend ledger, reply cache and attempt records assume one question at a time (explicit since v1.0.1)."""
    entered, release, order = threading.Event(), threading.Event(), []

    def slow(**request):
        order.append("start")
        entered.set()
        release.wait(10)
        order.append("end")
        return RecordingAPI()(**request)

    app = B1App(data_dir=tmp_path / "data", live=True, create=slow)
    document = app.open_document(pdf)
    first = threading.Thread(target=app.ask, args=(document, "How much did revenue grow?"))
    second = threading.Thread(target=app.ask_agent, args=(document, "Where did the factory open?"))
    first.start()
    assert entered.wait(5)
    second.start()
    time.sleep(0.3)
    assert order == ["start"]  # the agent question waits for the B1 question
    release.set()
    first.join(10)
    second.join(10)
    assert order[:2] == ["start", "end"]


def test_pipeline_renderer_gives_the_same_result_and_must_be_complete(tmp_path, pdf):
    from visualdoc.documents import render_pages

    texts = {page.page: page.text for page in extract_pages(pdf)}
    question = "How much did revenue grow?"
    plain = answer_question_b1(pdf, question, OfflineB1Reader(texts), page_texts=texts)
    rendered = answer_question_b1(pdf, question, OfflineB1Reader(texts), page_texts=texts,
                                  render=lambda pages: render_pages(pdf, pages))
    assert without_latency(plain.to_dict()) == without_latency(rendered.to_dict())
    with pytest.raises(ValueError, match="every selected page"):
        answer_question_b1(pdf, question, OfflineB1Reader(texts), page_texts=texts, render=lambda pages: {})


def test_page_image_cache_is_safe_under_concurrent_readers(tmp_path, pdf):
    app = B1App(data_dir=tmp_path / "data")
    document = app.open_document(pdf)
    expected = {page: app.page_png(document, page) for page in range(1, 6)}
    errors = []

    def reader(seed):
        try:
            for i in range(60):
                page = (seed + i) % 5 + 1
                assert app.page_png(document, page) == expected[page]
                app._thumbnails.update({("other", seed * 1000 + i): b""})  # force evictions
        except Exception as error:  # noqa: BLE001 - reported below
            errors.append(error)

    threads = [threading.Thread(target=reader, args=(seed,)) for seed in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert not errors


def test_a_failed_pass_does_not_keep_its_model_alive(tmp_path):
    """The traceback of a failed build must not hold the pass's model (its memory is freed before re-raising)."""
    import gc
    import weakref

    from test_visual_index import fake_colqwen2_parts
    from visualdoc.visual_index import ColQwen2Encoder

    _, Model, Processor, png = fake_colqwen2_parts()
    towers = []

    def load():
        model = Model()

        def fail(*args, **kwargs):
            raise RuntimeError("CUDA out of memory (simulated)")

        model.vlm.visual.forward = fail
        towers.append(weakref.ref(model.vlm.visual))
        return model

    encoder = ColQwen2Encoder(work_dir=tmp_path / "work", device="cpu", load_model=load, load_processor=Processor)
    with pytest.raises(RuntimeError, match="out of memory") as failure:
        encoder.encode_pages({1: png(1)[0]})
    gc.collect()
    assert failure.value is not None and towers[0]() is None


def test_the_v1_0_1_record_matches_its_commit_and_the_working_tree_is_the_latest_record():
    """Each code version is recorded (experiments/specs/app_v*.json). v1.0.1 is checked at its commit; the working
    tree backend matches the candidate. A presentation-only revision has a separate hash record."""
    import hashlib
    import subprocess
    from conftest import REPO_ROOT

    v101 = json.loads((REPO_ROOT / "experiments" / "specs" / "app_v1.0.1.json").read_text())
    for path, expected in v101["code_sha256"].items():
        blob = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{v101['commit']}:{path}"], check=True,
                              capture_output=True).stdout
        assert hashlib.sha256(blob).hexdigest() == expected, path
    latest = json.loads((REPO_ROOT / "experiments" / "specs" / "app_v1.4.0.json").read_text())
    demo = json.loads((REPO_ROOT / "experiments" / "specs" / "demo_ui_v1.json").read_text())
    for path, expected in latest["code_sha256"].items():
        if path == "src/visualdoc/streamlit_app.py":
            # The frozen candidate included this UI. Check its original bytes and the revised demo view.
            historical = subprocess.check_output(["git", "-C", str(REPO_ROOT), "show",
                                                  f"{demo['candidate_commit']}:{path}"])
            assert hashlib.sha256(historical).hexdigest() == expected
            expected = demo["ui_sha256"]
        assert hashlib.sha256((REPO_ROOT / path).read_bytes()).hexdigest() == expected, path
    conversation = (REPO_ROOT / "src" / "visualdoc" / "conversation.py").read_bytes()
    assert hashlib.sha256(conversation).hexdigest() == demo["conversation_sha256"]
