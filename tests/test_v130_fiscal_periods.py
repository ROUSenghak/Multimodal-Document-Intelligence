"""v1.3.0 conditions: C5 the document's own fiscal-period definitions given to the reader; C6 OCR for unreadable text
layers. Interface tests on generated PDFs with offline or mocked readers; nothing here is a model result."""
import json

import pymupdf
import pytest

from test_app import RecordingAPI, make_pdf
from test_agent import Script, abstain
from visualdoc.agent import run_agent
from visualdoc.app import B1App
from visualdoc.documents import fiscal_period_definitions, fiscal_period_note, is_fiscal_definition, text_layer_garbled

DEFINITIONS = [
    'References to "fiscal year 2024" or similar references refer to the fiscal year ended February 1, 2025.',
    "The fiscal years ended March 29, 2025 (“fiscal 2025”) and March 30, 2024 (“fiscal 2024”) each consisted of 52 weeks.",
    "As used herein, “Fiscal 2025” and “Fiscal 2024” refer to the 52-week period ended February 1, 2025 and the 53-week period ended February 3, 2024.",
    'References to "fiscal year 2024" or "fiscal 2024" refer to the period from February 4, 2024 to February 1, 2025, which consists of a 52-week year.',
]
NOT_DEFINITIONS = [
    "For a comparison of Fiscal 2024 and Fiscal 2023, refer to Item 7 of our Annual Report for the year ended February 3, 2024.",
    "Net sales increased 2.2% to $14.88 billion in fiscal 2024 from $14.56 billion in fiscal 2023.",
    "The fiscal years ended December 28, 2024 and December 30, 2023 each consisted of 52 weeks.",
    "As of February 1, 2025, we operated 856 stores.",
]


@pytest.mark.parametrize("sentence", DEFINITIONS)
def test_definitions_are_recognised(sentence):
    assert is_fiscal_definition(sentence.rstrip("."))


@pytest.mark.parametrize("sentence", NOT_DEFINITIONS)
def test_cross_references_and_plain_dates_are_not(sentence):
    assert not is_fiscal_definition(sentence.rstrip("."))


def test_the_note_quotes_the_document_with_pages():
    pages = {3: "Introduction. " + DEFINITIONS[0] + " Other text.", 9: "No definition here."}
    found = fiscal_period_definitions(pages)
    assert found == [(3, DEFINITIONS[0].rstrip("."))]
    note = fiscal_period_note(found)
    assert 'p. 3: "References to "fiscal year 2024"' in note and "period-end dates" in note
    assert fiscal_period_note([]) is None


@pytest.fixture
def fiscal_pdf(tmp_path):
    document = pymupdf.open()
    texts = ["Annual report. " + DEFINITIONS[0] + " " + "Our stores sell apparel and accessories. " * 8,
             "Consolidated balance sheets February 1, 2025 February 3, 2024 Total assets 488,441 476,947. " * 4,
             "Risk factors and other matters for the business. " * 10]
    for text in texts:
        document.new_page(width=612, height=792).insert_textbox((50, 50, 560, 740), text, fontsize=10)
    path = tmp_path / "fiscal.pdf"
    document.save(path)
    return path


def test_b1_sends_the_note_after_the_question_and_retrieves_with_the_question_alone(tmp_path, fiscal_pdf):
    api = RecordingAPI({"answer": "488,441", "cited_pages": [2], "evidence": [{"page": 2, "quote": "Total assets 488,441"}]})
    app = B1App(data_dir=tmp_path / "data", live=True, create=api)
    document = app.open_document(fiscal_pdf)
    answer = app.ask(document, "What were total assets at the end of fiscal year 2024?")
    text = json.dumps(api.requests[0]["messages"])
    assert "How this document names its fiscal years" in text and "fiscal year ended February 1, 2025" in text
    assert answer.result.question == "What were total assets at the end of fiscal year 2024?"  # retrieval used this


def test_documents_without_a_definition_send_unchanged_requests(tmp_path):
    from visualdoc.pipeline import answer_question_b1
    from visualdoc.documents import extract_pages
    pdf = make_pdf(tmp_path / "plain.pdf")
    api = RecordingAPI()
    app = B1App(data_dir=tmp_path / "data", live=True, create=api)
    document = app.open_document(pdf)
    assert app.fiscal_note(document) is None
    answer = app.ask(document, "How much did revenue grow?")
    reference = answer_question_b1(pdf, "How much did revenue grow?", RecordingAPI(), k=4,
                                   page_texts={p.page: p.text for p in extract_pages(pdf)})
    assert answer.result.request_fingerprint == reference.request_fingerprint


def test_the_agent_sees_the_note_in_its_first_message(tmp_path, fiscal_pdf):
    app = B1App(data_dir=tmp_path / "data")
    document = app.open_document(fiscal_pdf)
    seen = {}

    def create(**request):
        seen["first"] = request["messages"][1]["content"][0]["text"]
        return Script([("finish", abstain())])(**request)

    app.live, app.create = True, create
    app.ask_agent(document, "What were total assets at the end of fiscal year 2024?")
    assert "How this document names its fiscal years" in seen["first"]


def test_a_garbled_text_layer_is_detected():
    garbage = "'$ \"#( & & \" #&+ & ## \" '( ( ! \"(' .<=G BBI5@ ,9DCFH CB CFA % CF BBI5@ ,9DCFH 7CBH5=BG :CFK5F8 @CC?=B; " * 4
    assert text_layer_garbled(garbage)
    assert not text_layer_garbled("Net sales increased to $3,876.5 million in fiscal year 2024 from $3,559.4 million. " * 4)
    assert not text_layer_garbled("Deposit per Aircraft: [***] Invoice Escalation [***] Research & development (1,234) " * 6)


def test_a_fiscal_period_table_is_a_definition():
    flattened = ("The following fiscal periods are presented in this report: Fiscal Year Ended Number of Weeks 2024 "
                 "February 1, 2025 52 2023 February 3, 2024 53 2022 January 28, 2023 52")
    assert is_fiscal_definition(flattened)
    assert not is_fiscal_definition("Future lease payments by fiscal year: 2025 $271 2026 260 2027 245")
