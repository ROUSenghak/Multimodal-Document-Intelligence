"""v1.3.1, performance conditions P5 (page texts stored on disk) and P6 (page-parallel OCR): the text is unchanged."""

import json

import pymupdf
import pytest

from test_app import RecordingAPI, make_pdf
from visualdoc import app as app_module, documents
from visualdoc.app import B1App
from visualdoc.documents import PageTextStore, extract_pages, ocr_page_texts, page_text
from visualdoc.pipeline import answer_question_b1


@pytest.fixture
def scanned_pdf(tmp_path):
    """Five born-digital pages followed by the first four as images only (they go through OCR)."""
    source = make_pdf(tmp_path / "digital.pdf")
    out = tmp_path / "mixed_scanned.pdf"
    with pymupdf.open(source) as digital, pymupdf.open() as mixed:
        mixed.insert_pdf(digital)
        for page in list(digital)[:4]:
            image = page.get_pixmap(dpi=200, alpha=False).tobytes("png")
            new = mixed.new_page(width=page.rect.width, height=page.rect.height)
            new.insert_image(new.rect, stream=image)
        mixed.save(out)
    return out


def reference_texts(path):
    return {page.page: page.text for page in extract_pages(path)}  # v1.3.0's policy, sequential, in one process


def no_pdf_reads(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the page text was extracted although a valid stored entry exists")
    monkeypatch.setattr(app_module, "page_text", refuse)
    monkeypatch.setattr(app_module, "ocr_page_texts", refuse)


# --- P6: page-parallel OCR ------------------------------------------------------------------------------------------


def test_parallel_ocr_equals_sequential_ocr_page_for_page(scanned_pdf):
    expected = extract_pages(scanned_pdf)
    need = [p.page for p in expected if p.ocr_used]
    assert len(need) == 4 and all(len(expected[n - 1].text.split()) > 5 for n in need)  # OCR read real text
    parallel, workers = ocr_page_texts(scanned_pdf, need, workers=3)
    assert workers == 3
    assert [parallel[n] for n in need] == [expected[n - 1] for n in need]  # text, word count and OCR flag


def test_a_single_worker_or_page_runs_in_process(scanned_pdf, monkeypatch):
    def no_pool(*args, **kwargs):
        raise AssertionError("no process pool for one worker")
    monkeypatch.setattr(documents, "ProcessPoolExecutor", no_pool)
    assert ocr_page_texts(scanned_pdf, [6, 7], workers=1)[1] == 1
    assert ocr_page_texts(scanned_pdf, [6], workers=4)[1] == 1


def test_a_broken_pool_falls_back_to_sequential_ocr(scanned_pdf, monkeypatch):
    class Broken:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            raise documents.BrokenProcessPool("a worker was killed")

        def __exit__(self, *args):
            return False
    monkeypatch.setattr(documents, "ProcessPoolExecutor", Broken)
    texts, workers = ocr_page_texts(scanned_pdf, [6, 7], workers=2)
    assert workers == 1 and {n: t.text for n, t in texts.items()} == {n: reference_texts(scanned_pdf)[n] for n in (6, 7)}


def test_default_workers_respect_the_cpu_quota_and_the_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "cpu_quota", lambda: 2)
    assert B1App(data_dir=tmp_path / "a").ocr_workers == 2
    monkeypatch.setattr(app_module, "cpu_quota", lambda: 64)
    assert B1App(data_dir=tmp_path / "b").ocr_workers == 4
    assert B1App(data_dir=tmp_path / "c", ocr_workers=1).ocr_workers == 1
    for bad in (0, -1, True, 2.0):
        with pytest.raises(ValueError):
            B1App(data_dir=tmp_path / "d", ocr_workers=bad)


def test_the_app_text_with_parallel_ocr_equals_the_frozen_policy(tmp_path, scanned_pdf):
    app = B1App(data_dir=tmp_path / "data", ocr_workers=2)
    document = app.open_document(scanned_pdf)
    assert document.ocr_pages == (6, 7, 8, 9) and not document.born_digital
    texts = app.page_texts(document)
    assert texts == reference_texts(scanned_pdf) and list(texts) == sorted(texts)
    assert app.text_stats[document.sha256]["ocr_workers"] == 2


# --- P5: the page-text store --------------------------------------------------------------------------------------


def test_reopening_after_a_restart_reads_the_stored_text(tmp_path, scanned_pdf, monkeypatch):
    first = B1App(data_dir=tmp_path / "data", ocr_workers=2)
    document = first.open_document(scanned_pdf)
    cold = first.page_texts(document)
    assert first.text_stats[document.sha256]["text_cache"] == "miss"
    no_pdf_reads(monkeypatch)  # a restart: a new app on the same data directory
    second = B1App(data_dir=tmp_path / "data")
    again = second.open_document(scanned_pdf)
    assert second.text_stats[again.sha256]["text_cache"] == "hit"
    assert again == document  # same SHA-256, page count, OCR pages and born-digital flag
    assert second.page_texts(again) == cold == reference_texts(scanned_pdf)


def test_same_requests_from_stored_and_fresh_text(tmp_path, scanned_pdf):
    question = "How much did revenue grow?"
    fresh = B1App(data_dir=tmp_path / "data", live=True, create=RecordingAPI())
    a = fresh.ask(fresh.open_document(scanned_pdf), question)
    restarted = B1App(data_dir=tmp_path / "data", live=True, create=RecordingAPI())
    document = restarted.open_document(scanned_pdf)
    assert restarted.text_stats[document.sha256]["text_cache"] == "hit"
    b = restarted.ask(document, question)
    reference = answer_question_b1(scanned_pdf, question, RecordingAPI(), primary_retriever=restarted.visual_retriever(document), k=4)
    assert a.result.request_fingerprint == b.result.request_fingerprint == reference.request_fingerprint
    assert a.result.grounding == b.result.grounding == reference.grounding


def test_another_pdf_never_reads_this_pdfs_entry(tmp_path, scanned_pdf):
    app = B1App(data_dir=tmp_path / "data")
    document = app.open_document(scanned_pdf)
    app.page_texts(document)
    other_pdf = make_pdf(tmp_path / "other.pdf")
    with pymupdf.open(other_pdf) as pdf:
        pdf[0].insert_text((72, 700), "A different document.")
        pdf.save(tmp_path / "other2.pdf")
    other = B1App(data_dir=tmp_path / "data").open_document(tmp_path / "other2.pdf")
    assert other.sha256 != document.sha256
    store = PageTextStore(tmp_path / "data" / "page_text")
    store.path(other.sha256).write_bytes(store.path(document.sha256).read_bytes())  # a copied entry
    assert store.load(other.sha256, other.page_count) == (None, "invalid: stored for another document")
    restarted = B1App(data_dir=tmp_path / "data")
    reopened = restarted.open_document(tmp_path / "other2.pdf")
    assert restarted.page_texts(reopened) == reference_texts(tmp_path / "other2.pdf")


@pytest.mark.parametrize("damage", ["truncate", "not json", "edit text", "other policy", "page count", "empty"])
def test_a_damaged_entry_is_never_used_and_is_rewritten(tmp_path, scanned_pdf, damage):
    app = B1App(data_dir=tmp_path / "data")
    document = app.open_document(scanned_pdf)
    expected = app.page_texts(document)
    path = app.text_store.path(document.sha256)
    raw = path.read_bytes()
    record = json.loads(raw)
    if damage == "truncate":
        path.write_bytes(raw[: len(raw) // 2])
    elif damage == "not json":
        path.write_bytes(b"\x00\xff garbage")
    elif damage == "edit text":
        record["pages"][0]["text"] = "Revenue grew 900 %."
        path.write_text(json.dumps(record))
    elif damage == "other policy":
        record["policy"]["ocr_dpi"] = "300"
        path.write_text(json.dumps(record))
    elif damage == "page count":
        record["page_count"] = 3
        record["pages"] = record["pages"][:3]
        record["pages_sha256"] = documents.hashlib.sha256(documents._canonical(record["pages"])).hexdigest()
        path.write_text(json.dumps(record))
    else:
        path.write_bytes(b"")
    pages, status = app.text_store.load(document.sha256, document.page_count)
    assert pages is None and status.startswith("invalid")
    restarted = B1App(data_dir=tmp_path / "data")
    reopened = restarted.open_document(scanned_pdf)
    assert restarted.text_stats[reopened.sha256]["text_cache"].startswith("invalid")
    assert restarted.page_texts(reopened) == expected  # extracted again
    assert app.text_store.load(document.sha256, document.page_count)[1] == "hit"  # and rewritten


def test_a_policy_change_is_a_miss(tmp_path, scanned_pdf, monkeypatch):
    app = B1App(data_dir=tmp_path / "data")
    app.page_texts(app.open_document(scanned_pdf))
    monkeypatch.setattr(documents, "OCR_DPI", 300)  # e.g. another OCR resolution
    restarted = B1App(data_dir=tmp_path / "data")
    assert restarted.text_store.policy_id != app.text_store.policy_id
    restarted.open_document(scanned_pdf)
    assert list(restarted.text_stats.values())[0]["text_cache"] == "miss"


def test_keys_are_content_hashes_never_names(tmp_path):
    store = PageTextStore(tmp_path)
    for bad in ("../../etc/passwd", "ABC", "a" * 63, "a" * 64 + "/x", None):
        with pytest.raises(ValueError):
            store.path(bad)
    assert store.path("a" * 64).parent.parent == tmp_path


def test_writes_are_atomic_and_leave_no_temporary_files(tmp_path, scanned_pdf, monkeypatch):
    app = B1App(data_dir=tmp_path / "data")
    document = app.open_document(scanned_pdf)
    app.page_texts(document)
    folder = app.text_store.path(document.sha256).parent
    assert [p.name for p in folder.iterdir()] == [f"{document.sha256}.json"]

    def crash(*args):
        raise OSError("disk full")
    monkeypatch.setattr(documents.os, "replace", crash)  # an interrupted rewrite keeps the previous entry intact
    with pytest.raises(OSError):
        app.text_store.save(document.sha256, [page_text(pymupdf.open(scanned_pdf)[0])])
    assert [p.name for p in folder.iterdir()] == [f"{document.sha256}.json"]
    assert app.text_store.load(document.sha256, document.page_count)[1] == "hit"


def test_an_upload_and_a_library_copy_share_the_same_content_entry(tmp_path, scanned_pdf):
    app = B1App(data_dir=tmp_path / "data")
    uploaded = app.save_upload(scanned_pdf.read_bytes(), "../../renamed.pdf")
    app.page_texts(uploaded)
    restarted = B1App(data_dir=tmp_path / "data")
    local = restarted.open_document(scanned_pdf)
    assert local.sha256 == uploaded.sha256 and restarted.text_stats[local.sha256]["text_cache"] == "hit"
    assert sorted(p.name for p in (tmp_path / "data" / "page_text").rglob("*")
                  if p.is_file()) == [f"{uploaded.sha256}.json"]  # named by content only
