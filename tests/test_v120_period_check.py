"""v1.2.0, condition C4: a warning when a numeric answer is printed in another year's column. Never changes an answer.
Interface tests on generated tables and scripted models."""
import json
from types import SimpleNamespace

import pymupdf
import pytest

from test_agent import Script, finish, operand, run  # noqa: F401
from test_app import RecordingAPI
from visualdoc.agent import run_agent
from visualdoc.app import B1App
from visualdoc.citations import period_column_check

TABLE = "CONSOLIDATED STATEMENTS OF INCOME\nFiscal Year\n2024 2023 2022\nNet sales 11,861,335 11,147,720 10,119,000\n" \
        "Net income 392,738 39,580 49,899\n"


def test_the_column_of_a_value_is_read_from_the_year_header():
    pages = {7: TABLE}
    assert period_column_check("What were net sales in fiscal year 2024?", "11,147,720", pages) == ("2024", "2023", 7)
    assert period_column_check("What were net sales in fiscal year 2024?", "$11,861,335 thousand", pages) is None
    assert period_column_check("How did net sales change from 2023 to 2024?", "11,147,720", pages) is None  # 2 years
    assert period_column_check("What were net sales?", "11,147,720", pages) is None  # no year asked
    dated = TABLE.replace("2024 2023 2022", "February 1, 2025 February 3, 2024 January 28, 2023")
    assert period_column_check("What were net sales in fiscal 2024?", "11,147,720", {7: dated}) is None  # ambiguous


@pytest.fixture
def table_pdf(tmp_path):
    document = pymupdf.open()
    for text in ["Annual report 2024. " * 40, TABLE, "Risk factors and other matters. " * 40]:
        document.new_page(width=612, height=792).insert_textbox((50, 50, 560, 740), text, fontsize=10)
    path = tmp_path / "table.pdf"
    document.save(path)
    return path


class Doc:
    def __init__(self, path):
        from visualdoc.documents import extract_pages, render_pages
        self.path, self.texts = path, {p.page: p.text for p in extract_pages(path)}
        self.page_count, self._render = len(self.texts), render_pages

    def page_png(self, page):
        return self._render(self.path, [page])[page]

    def page_texts(self):
        return self.texts

    def ocr_pages(self):
        return frozenset()

    def search(self, query):
        return [(2, 1.0), (1, 0.5), (3, 0.2)], "visual", None


def test_the_agent_warns_on_a_prior_year_value_and_keeps_its_answer(table_pdf):
    doc = Doc(table_pdf)
    question = "What were net sales in fiscal year 2024, in thousands of dollars?"
    result = run_agent(question, doc, Script([finish("11,147,720", [2], quote="Net sales 11,861,335 11,147,720")]),
                       warm_pages=[2, 1], retriever="visual")
    assert result.answer == "11,147,720" and any("2023 column" in w for w in result.warnings)
    right = run_agent(question, doc, Script([finish("11,861,335", [2], quote="Net sales 11,861,335 11,147,720")]),
                      warm_pages=[2, 1], retriever="visual")
    assert not any("column" in w for w in right.warnings)


def test_a_calculator_operand_from_another_column_is_flagged(table_pdf):
    doc = Doc(table_pdf)
    calc = ("calculate", {"operands": [operand("ni", "Net income", "39,580", 2, "Net income 392,738 39,580", period="FY2024"),
                                       operand("ns", "Net sales", "11,861,335", 2, "Net sales 11,861,335 11,147,720",
                                               period="FY2024")],
                          "expression": "ni / ns * 100", "metric": None, "output_scale": None, "decimals": 2})
    script = Script([calc, finish(0.33, [2], quote="Net income 392,738 39,580", calculation_id="c1")])
    result = run_agent("What was the net margin in fiscal year 2024?", doc, script, warm_pages=[2, 1], retriever="visual")
    assert result.calculation_id == "c1" and any("operand ni" in w and "2023 column" in w for w in result.warnings)


def test_b1_answers_carry_the_warning(tmp_path, table_pdf):
    api = RecordingAPI({"answer": "11,147,720", "cited_pages": [2], "evidence": [{"page": 2, "quote": "Net sales 11,861,335"}]})
    app = B1App(data_dir=tmp_path / "data", live=True, create=api)
    answer = app.ask(app.open_document(table_pdf), "What were net sales in fiscal year 2024?")
    assert answer.result.reply.answer == "11,147,720" and any("2023 column" in w for w in answer.warnings)
    assert "warnings" in answer.to_dict()


def test_a_non_calendar_fiscal_year_silences_the_check():
    """Retail filings label columns by period-end year (fiscal 2024 = the column dated 2025): undecidable, no warning."""
    pages = {7: TABLE}
    question = "What were net sales in fiscal year 2024?"
    assert period_column_check(question, "11,147,720", pages, [TABLE]) == ("2024", "2023", 7)
    retail = ["Our fiscal year ends on the Saturday closest to January 31.", TABLE]
    assert period_column_check(question, "11,147,720", pages, retail) is None
    assert period_column_check(question, "11,147,720", pages, ["We report on a 52-53 week fiscal year.", TABLE]) is None
