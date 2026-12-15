"""The Streamlit demo front end (src/visualdoc/streamlit_app.py), driven by streamlit.testing.AppTest.

Interface tests only: every model reply is the offline placeholder or a MOCKED API response, so nothing
here is evidence of model accuracy. Each test injects its own B1App (tmp data dir, no network) through
session state before the first run. The main `.venv` has no streamlit: the file is skipped there.
"""

import re
import threading
import time
from pathlib import Path

import pymupdf
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from test_agent import PAGES, Script, operand  # noqa: E402
from test_app import TOPICS, RecordingAPI, make_pdf  # noqa: E402
from test_app_v1 import FINISH_495, AgentAPI  # noqa: E402
from visualdoc import streamlit_app as ui  # noqa: E402
from visualdoc.app import REPO_ROOT, B1App  # noqa: E402
from visualdoc.retrieval import BM25Index  # noqa: E402

APP_FILE = str(Path(__file__).resolve().parents[1] / "src" / "visualdoc" / "streamlit_app.py")
QUOTE_P1 = "In this report revenue grew to 495 million dollars."
QUOTE_P3 = "In this report the board met four times."


class OpenAILikeError(Exception):
    """Shaped like openai.APIConnectionError: a plain Exception, not a ValueError."""


def start(app, samples, *, workflow="b1", research=False, chat=False):
    """An AppTest over the demo with `app` and `samples` injected, run once.

    Conversational replies are off unless asked for: these tests pin the evaluated one-question path (each question
    sent as typed, one reader call); test_conversation.py covers the conversation layer.
    """
    at = AppTest.from_file(APP_FILE, default_timeout=60)
    at.session_state["_app_override"] = app
    at.session_state["_samples_override"] = samples
    at.session_state["workflow"] = workflow
    at.session_state["research"] = research
    at.session_state["chat_mode"] = chat
    return at.run()


def ask(at, question):
    at.chat_input(key="chat_input").set_value(question)
    return at.run()


def texts(elements):
    return [element.value for element in elements]


def thread(at):
    (only,) = [t for t in at.session_state["threads"].values() if t] or [[]]
    return only


def cite_buttons(at):
    return {b.label: b for b in at.button if b.key and b.key.startswith("cite-")}


def no_exception(at):
    assert not at.exception, [e.value for e in at.exception]


@pytest.fixture
def pdf(tmp_path):
    return make_pdf(tmp_path / "report.pdf")


@pytest.fixture
def samples(pdf):
    return {"Report": (pdf, ["How much did revenue grow?", "Where did the new factory open?"])}


def live_app(tmp_path, create, **options):
    return B1App(data_dir=tmp_path / "data", live=True, create=create, **options)


# --- loading, offline -------------------------------------------------------------------------------


def test_sample_loads_with_card_index_status_and_suggestions_that_ask(tmp_path, samples):
    """A sample shows its card, the BM25 'no visual index yet' status and two suggestions; one click asks."""
    at = start(B1App(data_dir=tmp_path / "data"), samples)
    no_exception(at)
    assert "**report.pdf**" not in texts(at.sidebar.markdown)  # the selectbox already names a sample
    assert "5 pages" in texts(at.caption)
    assert ":orange[●] Page search: keywords. Visual search is unavailable: no visual index yet" in texts(at.sidebar.caption)
    suggestions = [b for b in at.button if b.key and b.key.startswith("suggest-")]
    assert [b.label for b in suggestions] == samples["Report"][1]
    suggestions[0].click()
    at.run()
    no_exception(at)
    assert [t["question"] for t in thread(at)] == ["How much did revenue grow?"]
    assert not [b for b in at.button if b.key and b.key.startswith("suggest-")]  # suggestions give way to the thread


def test_offline_placeholder_is_labelled_and_never_looks_like_an_answer(tmp_path, samples):
    """Offline: st.info 'no answer generated', no st.success, no 'found on the page' evidence lines, no cost."""
    at = ask(start(B1App(data_dir=tmp_path / "data"), samples, research=True), "How much did revenue grow?")
    no_exception(at)
    assert any("Offline mode: no answer generated" in text for text in texts(at.info)) and not at.success
    assert not any("found on the page" in text or "not found word for word" in text for text in texts(at.markdown))
    assert any("no cost (offline)" in text for text in texts(at.caption))
    assert "Pages it would read" in texts(at.caption) and "Sources" not in texts(at.caption)
    assert at.session_state["view_marks"] == {}  # a placeholder quote is never highlighted


def test_offline_agent_reports_zero_model_calls(tmp_path, samples):
    at = ask(start(B1App(data_dir=tmp_path / "data"), samples, workflow="agent", research=True),
             "How much did revenue grow?")
    no_exception(at)
    assert any("0 model calls" in caption for caption in texts(at.caption))
    cost_table = next(frame.value for frame in at.dataframe if "item" in frame.value.columns)
    assert cost_table.loc[cost_table["item"] == "model calls", "value"].item().startswith("0 /")


# --- live, mocked replies ----------------------------------------------------------------------------


def test_live_answer_cites_pages_drives_the_viewer_and_highlights(tmp_path, samples):
    """Mocked live B1 reply citing p. 3 and p. 1: answer shown, viewer on p. 3 with the quote; clicks move it."""
    payload = {"answer": "four times; 495 million dollars", "cited_pages": [3, 1],
               "evidence": [{"page": 3, "quote": QUOTE_P3}, {"page": 1, "quote": QUOTE_P1}]}
    app = live_app(tmp_path, RecordingAPI(payload))
    at = ask(start(app, samples), "How many times did the board meet, and how much did revenue grow?")
    no_exception(at)
    assert "four times; 495 million dollars" in texts(at.markdown)
    assert "Sources" in texts(at.caption)
    buttons = cite_buttons(at)
    assert set(buttons) == {"Page 3", "Page 1"}
    assert at.session_state["view_page"] == 3
    assert at.session_state["view_marks"] == {3: [QUOTE_P3], 1: [QUOTE_P1]}
    assert any("evidence highlighted" in text for text in texts(at.caption))
    assert sum("found on the page" in text for text in texts(at.markdown)) == 1  # both quotes in one block
    buttons["Page 1"].click()
    at.run()
    no_exception(at)
    assert at.session_state["view_page"] == 1
    assert app.spent_usd > 0


def test_quote_not_on_the_page_says_so_and_is_not_highlighted(tmp_path, samples):
    """A mocked quote absent from the cited page: 'not found verbatim' wording and no highlight marks."""
    payload = {"answer": 495, "cited_pages": [1],
               "evidence": [{"page": 1, "quote": "Turnover collapsed to twelve euros in Paris last spring."}]}
    at = ask(start(live_app(tmp_path, RecordingAPI(payload)), samples), "How much did revenue grow?")
    no_exception(at)
    assert any("not found word for word on the page" in text for text in texts(at.markdown))
    assert at.session_state["view_page"] == 1 and at.session_state["view_marks"] == {}
    assert not any("evidence highlighted" in text for text in texts(at.caption))
    assert any("supporting quote was not found" in text for text in texts(at.caption))  # said without opening a panel


def test_abstention_is_worded_as_such_without_sources(tmp_path, samples):
    """A mocked 'Not answerable' reply: plain abstention wording, 'Pages read' instead of 'Sources', no quote lines."""
    payload = {"answer": "Not answerable", "cited_pages": [], "evidence": []}
    at = ask(start(live_app(tmp_path, RecordingAPI(payload)), samples), "Who is the chief executive?")
    no_exception(at)
    assert any(text.startswith("I couldn't find this in the pages I read") for text in texts(at.markdown))
    assert "Sources" not in texts(at.caption) and "Pages read" in texts(at.caption)
    assert not any("found on the page" in text for text in texts(at.markdown))


@pytest.mark.parametrize("cited", [[1, 1], [1, 99]], ids=["duplicate-page", "page-beyond-the-pdf"])
def test_malformed_citations_do_not_crash_the_page(tmp_path, samples, cited):
    """A mocked reply citing a page twice or a page the PDF does not have still renders (no exception)."""
    payload = {"answer": 495, "cited_pages": cited, "evidence": [{"page": p, "quote": QUOTE_P1} for p in cited]}
    at = ask(start(live_app(tmp_path, RecordingAPI(payload)), samples), "How much did revenue grow?")
    assert not at.exception, f"APP DEFECT: cited_pages={cited} crashes the page: {[e.value for e in at.exception]}"


@pytest.mark.parametrize("research", [False, True], ids=["user", "research"])
def test_agent_calculation_shows_unit_scale_and_two_citations(tmp_path, research):
    """Scripted (mocked) agent: a sum of two operands on pp. 2-3, shown with USD and millions, two citations."""
    document = pymupdf.open()
    for text in PAGES[:4]:
        document.new_page(width=612, height=792).insert_textbox((50, 50, 560, 740), text, fontsize=11)
    document.save(tmp_path / "fin.pdf")
    calculate = ("calculate", {"operands": [operand("debt", "Long-term debt", "6,692", 2, "Long-term debt 6,692"),
                                            operand("income", "Net income", "5,007", 3, "Net income 5,007")],
                               "expression": "debt + income", "metric": None, "roles": None, "output_scale": None,
                               "decimals": 0})
    finish = ("finish", {"answer": "11,699", "cited_pages": [2, 3], "calculation_id": "c1",
                         "evidence": [{"page": 2, "quote": "Long-term debt 6,692"},
                                      {"page": 3, "quote": "Net income 5,007"}]})
    app = live_app(tmp_path, Script([calculate, finish]))
    at = start(app, {"Fin": (tmp_path / "fin.pdf", [])}, workflow="agent", research=research)
    ask(at, "What is long-term debt plus net income in FY2021?")
    no_exception(at)
    assert "11,699" in texts(at.markdown)
    (calc,) = [text for text in texts(at.markdown) if text.startswith("Long-term debt (")]
    assert "**\\$6,692 million**" in calc and "6,692 \\+ 5,007 = **\\$11,699 million**" in calc
    assert set(cite_buttons(at)) == {"Page 2", "Page 3"}
    assert any("The model chose this formula" in text for text in texts(at.caption))
    internals = [text for text in texts(at.caption) + texts(at.markdown)
                 if re.search(r"model calls|charged|gpt-|debt \\\+ income", text)]
    assert bool(internals) == research  # costs, calls, model names and variable names: technical details only
    if research:  # the trace tab lists the calculation with its operands
        assert any("c1: expression = \\$11,699 million" in text for text in texts(at.markdown))


def calc(formula, operands, result, unit="ratio", scale=None, mode="expression"):
    return {"formula": formula, "result": result, "unit": unit, "scale": scale, "mode": mode, "operands": [
        {"id": i, "label": i, "value": v, "unit": u, "scale": s, "period": "FY2024", "page": 1} for i, v, u, s in operands]}


@pytest.mark.parametrize("record, expression, value", [
    (calc("na / total * 100", [("na", "3,168.1", "USD", "millions"), ("total", "$5,380", "USD", "millions")], "58.89"),
     "(3,168.1 / 5,380) × 100", "58.89%"),
    (calc("a - b", [("a", "(1,234)", "USD", "thousands"), ("b", "56", "USD", "thousands")], "-1290", "USD", "thousands"),
     "(−1,234) - 56", "−$1,290 thousand"),
    (calc("a / b", [("a", "1.2", "USD", "billions"), ("b", "300", "shares", "millions")], "4", "USD per share"),
     "$1.2 billion / 300 million shares", "$4 per share"),
    (calc("net_income / revenue * 100", [("x", "5", "USD", "units"), ("y", "50", "USD", "units")], "10", "percent",
          mode="metric"), "(net income / revenue) × 100", "10%"),
], ids=["share", "negative", "mixed-scales", "named-metric"])
def test_calculations_are_written_with_figures_not_variable_names(record, expression, value):
    assert ui.calc_expression(record) == expression and ui.calc_value(record) == value


@pytest.mark.parametrize("printed", ["$(45)", "$ (45)", "($45)", "(45)", "$-45", "-45", "−$45"])
def test_a_negative_figure_keeps_its_sign(printed):
    assert ui.amount(printed, "USD", "millions") == "−$45 million"


def test_parentheses_are_added_only_around_a_quotient():
    operands = [{"id": i, "value": v, "unit": "USD", "scale": "millions"} for i, v in (("b", "10"), ("c", "40"))]
    record = {"mode": "expression", "operands": operands, "unit": "ratio", "result": "-24"}
    assert ui.calc_expression({**record, "formula": "1 - b / c * 100"}) == "1 - 10 / 40 × 100"
    assert ui.calc_expression({**record, "formula": "b / c * 100"}) == "(10 / 40) × 100"


def test_a_quote_along_a_table_row_is_located(tmp_path):
    """Cells of one row are separate text blocks: search_for misses the row, the row match finds it and nothing else."""
    document = pymupdf.open()
    page = document.new_page()
    for y, cells in ((100, ["Net Sales", "$", "975.5", "$", "3,168.1"]), (120, ["Dolls", "$", "441.9", "$", "1,280.1"])):
        for x, cell in zip((60, 200, 215, 300, 315), cells):
            page.insert_text((x, y), cell, fontsize=9)
    words = page.get_text("words")
    (rect,) = ui.row_rects(words, "Net Sales $ 975.5  $ 3,168.1")
    assert rect.x0 == pytest.approx(60, abs=1) and rect.x1 > 315 and 85 < rect.y0 < rect.y1 < 110
    assert ui.row_rects(words, "Net Sales $ 975.5 $ 1,280.1") == []  # figures of two rows


# --- failures and refusals -----------------------------------------------------------------------------


@pytest.mark.parametrize("error, says", [(TimeoutError("read timed out"), "The model did not answer in time."),
                                         (OpenAILikeError("Connection error."), "VisualDoc could not reach the model service.")],
                         ids=["timeout", "openai-like"])
def test_b1_api_failure_is_an_error_turn_and_keeps_the_history(tmp_path, samples, error, says):
    """A mocked create that fails on the 2nd call: a plain-language st.error turn naming the charged bound, a retry
    button, and the earlier turn kept."""
    calls = []

    def create(**request):
        calls.append(request)
        if len(calls) > 1:
            raise error
        return RecordingAPI()(**request)

    app = live_app(tmp_path, create)
    at = ask(ask(start(app, samples, research=True), "How much did revenue grow?"), "Where did the new factory open?")
    no_exception(at)
    assert [t["question"] for t in thread(at)] == ["How much did revenue grow?", "Where did the new factory open?"]
    assert "495" in texts(at.markdown)  # the first answer is still shown
    (shown,) = texts(at.error)
    assert shown.startswith(says)
    assert "charged" not in shown and any("cost upper bound" in t and "stays charged" in t for t in texts(at.caption))
    assert [b.label for b in at.button if b.key and b.key.startswith("retry-")] == ["Try again"]
    assert thread(at)[1]["charged"] > 0 and app.spent_usd > thread(at)[0]["answer"].charged_usd


def test_agent_api_failure_shows_the_b1_fallback(tmp_path, samples):
    """Mocked agent API failing on its first call: the B1 fallback answer is shown under a warning label."""
    app = live_app(tmp_path, AgentAPI([], fail_agent_at=1))
    at = ask(start(app, samples, workflow="agent"), "How much did revenue grow?")
    no_exception(at)
    assert any("This is the quick answer instead" in text for text in texts(at.warning))
    assert "495" in texts(at.markdown)


def test_agent_and_fallback_both_failing_is_an_error(tmp_path, samples):
    """Every mocked call fails: the agent turn says that Quick answer (B1) could not reply either (no exception)."""
    def create(**request):
        raise OpenAILikeError("Connection error.")

    at = ask(start(live_app(tmp_path, create), samples, workflow="agent"), "How much did revenue grow?")
    no_exception(at)
    assert any("Quick answer could not reply either" in text for text in texts(at.error))


def test_session_ceiling_refusal_is_an_error_turn(tmp_path, samples):
    """A tiny session ceiling: a plain refusal without amounts, no call sent, history kept."""
    api = RecordingAPI()
    app = live_app(tmp_path, api, session_ceiling_usd=1e-6)
    at = ask(ask(start(app, samples), "How much did revenue grow?"), "Where did the new factory open?")
    no_exception(at)
    errors = texts(at.error)
    assert len(errors) == 2 and all("was not sent" in e and "$" not in e for e in errors)
    assert not api.requests and app.spent_usd == 0 and len(thread(at)) == 2


def latex_spans(at):
    """Rendered strings holding two unescaped '$': Streamlit markdown would typeset the text between as LaTeX."""
    values = texts(at.markdown) + texts(at.caption) + texts(at.error) + texts(at.warning) + texts(at.info)
    return [value for value in values if len(re.findall(r"(?<!\\)\$", value)) >= 2]


def test_dollar_amounts_are_escaped_for_markdown(tmp_path, samples):
    """USD amounts in captions and error turns are escaped: an unescaped '$…$' pair renders as LaTeX."""
    answered = ask(start(live_app(tmp_path / "a", RecordingAPI()), samples), "How much did revenue grow?")
    refused = ask(start(live_app(tmp_path / "r", RecordingAPI(), session_ceiling_usd=1e-6), samples),
                  "How much did revenue grow?")
    offending = latex_spans(answered) + latex_spans(refused)
    assert not offending, f"APP DEFECT: {len(offending)} strings would render '$…$' as LaTeX: {offending}"


# --- documents, uploads ------------------------------------------------------------------------------


def test_each_document_keeps_its_own_thread_and_the_viewer_resets(tmp_path, pdf):
    """Switching documents hides A's turns under B, resets the viewer to p. 1, and switching back restores A."""
    other = make_pdf(tmp_path / "other.pdf", ["cash flow rose sharply", "debt fell", "a new plant opened in Turin"])
    samples = {"A": (pdf, []), "B": (other, [])}
    payload = {"answer": "four times", "cited_pages": [3], "evidence": [{"page": 3, "quote": QUOTE_P3}]}
    at = ask(start(live_app(tmp_path, RecordingAPI(payload)), samples), "How many times did the board meet?")
    assert at.session_state["view_page"] == 3
    at.button(key="doc-B").click().run()
    no_exception(at)
    assert "How many times did the board meet?" not in texts(at.markdown) and "four times" not in texts(at.markdown)
    assert at.session_state["view_page"] == 1 and at.session_state["view_marks"] == {}
    at.button(key="doc-A").click().run()
    no_exception(at)
    assert "four times" in texts(at.markdown) and at.session_state["view_page"] == 3


def test_upload_valid_and_invalid_pdfs(tmp_path):
    """The uploader opens and selects a valid PDF (header shown, listed, no suggestions); a non-PDF shows the error."""
    app = B1App(data_dir=tmp_path / "data")
    at = start(app, {})
    at.file_uploader(key="upload").set_value(("my report.pdf", make_pdf(tmp_path / "u.pdf", TOPICS[:2]).read_bytes(),
                                              "application/pdf")).run()
    no_exception(at)
    assert "#### my report.pdf" in texts(at.markdown) and "2 pages" in texts(at.caption)
    assert [b.label for b in at.sidebar.button if b.key.startswith("doc-up-")] == ["my report.pdf"]
    assert not [b for b in at.button if b.key and b.key.startswith("suggest-")]
    at.file_uploader(key="upload").set_value(("page.pdf", b"<html>", "application/pdf")).run()
    no_exception(at)
    assert texts(at.sidebar.error) == ["the upload is not a PDF"]


def test_friendly_error_removes_server_paths_and_content_hash_names(tmp_path):
    """Unit test: data-dir and repository paths and 64-hex upload names never reach the page."""
    app = B1App(data_dir=tmp_path / "data")
    digest = "ab" * 32
    error = ValueError(f"cannot open '{app.data_dir}/uploads/{digest}.pdf' (see {REPO_ROOT}/data/cache/x.json)")
    shown = ui.friendly_error(error, app, "my.pdf")
    assert digest not in shown and str(tmp_path) not in shown and str(REPO_ROOT) not in shown
    assert shown == "cannot open my.pdf (see data/cache/x.json)"
    spaced = B1App(data_dir=tmp_path / "my data")
    shown = ui.friendly_error(ValueError(f"cannot read {spaced.data_dir}/uploads/{digest}.pdf"), spaced, "my.pdf")
    assert str(tmp_path) not in shown, f"APP DEFECT: a data dir with a space leaks its path: {shown!r}"


# --- research mode, retrieval plumbing, reruns, serialisation -------------------------------------------


def test_research_tabs_and_compare_run_the_other_workflow(tmp_path, samples):
    """Research mode (mocked live replies) shows the seven tabs; Compare runs the agent and tabulates both."""
    app = live_app(tmp_path, AgentAPI([FINISH_495]))
    at = ask(start(app, samples, research=True), "How much did revenue grow?")
    no_exception(at)
    assert [tab.label for tab in at.tabs] == ["Retrieval", "Trace", "Verification", "Pages & text", "Cost & model",
                                              "Compare", "Raw"]
    (compare,) = [b for b in at.button if b.key and b.key.startswith("compare-")]
    assert "(paid, at most \\$0.03)" in compare.label  # escaped: two bare "$" would typeset as LaTeX
    compare.click()
    at.run()
    no_exception(at)
    turn = thread(at)[0]
    assert turn["compare"] is not None and turn["compare"]["workflow"] == "agent"
    assert turn["compare"]["answer"] is not None and turn["compare"]["answer"].result.answer == 495
    table = [frame.value for frame in at.dataframe if "Deep analysis" in frame.value.columns]
    assert table and set(table[0].columns) == {"", "Quick answer", "Deep analysis"}


def test_paraphrases_retrieve_the_same_top_page(tmp_path, samples):
    """Plumbing test (BM25 over TOPICS, offline): two wordings of one question read the same top page first."""
    at = start(B1App(data_dir=tmp_path / "data"), samples)
    ask(ask(at, "Where did the new factory open?"), "In which city was the factory opened?")
    no_exception(at)
    first, second = (t["answer"].result.supplied_pages[0] for t in thread(at))
    assert first == second == 5


def test_each_document_is_opened_once_across_reruns(tmp_path, pdf):
    """open_document (hashing, profiling) runs once per document, not on every rerun or switch."""
    other = make_pdf(tmp_path / "other.pdf", ["cash flow rose sharply", "debt fell"])
    app = B1App(data_dir=tmp_path / "data")
    opened, original = [], app.open_document

    def spy(path, **kwargs):
        opened.append(Path(path).name)
        return original(path, **kwargs)

    app.open_document = spy
    at = start(app, {"A": (pdf, []), "B": (other, [])})
    at.run()
    at.button(key="doc-B").click().run()
    at.button(key="doc-A").click().run()
    ask(at, "How much did revenue grow?")
    no_exception(at)
    assert sorted(opened) == ["other.pdf", "report.pdf"]


def test_run_question_holds_the_shared_ask_lock(tmp_path, pdf):
    """Unit test: app.ask runs under ask_lock(app), and a second question waits while the lock is held."""
    app = B1App(data_dir=tmp_path / "data")
    document = app.open_document(pdf)
    seen, original = [], app.ask

    def ask_spy(doc, question, **kwargs):
        seen.append(ui.ask_lock(app).locked())
        return original(doc, question, **kwargs)

    app.ask = ask_spy
    turn = ui.run_question(app, document, "How much did revenue grow?", "b1")
    assert seen == [True] and turn["error"] is None and turn["answer"] is not None
    lock = ui.ask_lock(app)
    with lock:
        worker = threading.Thread(target=ui.run_question, args=(app, document, "Where did the factory open?", "b1"))
        worker.start()
        time.sleep(0.2)
        assert len(seen) == 1  # blocked behind the lock
    worker.join(10)
    assert len(seen) == 2


def test_bm25_ranks_used_by_research_mode_match_the_index(tmp_path, pdf):
    """Unit test: rankings() reports BM25 over the app's page texts and the reason visual retrieval is absent."""
    app = B1App(data_dir=tmp_path / "data")
    document = app.open_document(pdf)
    out = ui.rankings(app, document, "Where did the new factory open?")
    assert out["bm25"][0][0] == 5 == BM25Index(app.page_texts(document)).rank("new factory")[0][0]
    assert "visual" not in out and "visual_error" in out and str(tmp_path) not in out["visual_error"]


def test_a_turn_is_stored_before_run_question_returns(tmp_path, pdf, monkeypatch):
    """Unit test: with `thread`, the turn is kept and the viewer focused before control returns to Streamlit.

    A click during a long (paid) call makes Streamlit rerun at the caller's next `st` call; storing the turn
    inside run_question means that rerun cannot drop an answer that was already charged.
    """
    class State(dict):
        __getattr__, __setattr__ = dict.get, dict.__setitem__

    state = State()
    monkeypatch.setattr(ui.st, "session_state", state)  # focus_turn writes the viewer keys
    app = live_app(tmp_path, RecordingAPI())
    document = app.open_document(pdf)
    thread = []
    turn = ui.run_question(app, document, "How much did revenue grow?", "b1", thread)
    assert thread == [turn] and turn["answer"] is not None
    assert state["view_page"] == 1 and state["view_marks"] == {1: [QUOTE_P1]}


def test_index_status_reports_a_busy_encoder(tmp_path, pdf):
    """A ready index is reported as unusable for now while another index build holds the encoder."""
    from test_app import FakeEncoder
    from visualdoc.app import IndexJob

    app = B1App(data_dir=tmp_path / "data", encoder=FakeEncoder())
    document = app.open_document(pdf)
    assert ui.retrieval_status(app, document) == ("bm25", "no visual index yet")
    app.build_visual_index(document)
    assert ui.retrieval_status(app, document) == ("visual", None)
    app.index_jobs["other"] = IndexJob("other", "other.pdf", 3)  # state "running"
    status, reason = ui.retrieval_status(app, document)
    assert status == "busy" and "keyword search" in reason


# --- viewer ------------------------------------------------------------------------------------------


def test_viewer_navigation_zoom_and_recentre_on_a_highlight(tmp_path, samples):
    """Previous/next stop at the ends; a zoom shows the position sliders; a highlighted citation centres the window."""
    payload = {"answer": "four times", "cited_pages": [3], "evidence": [{"page": 3, "quote": QUOTE_P3}]}
    at = start(live_app(tmp_path, RecordingAPI(payload)), samples)
    assert at.button(key="view_prev").disabled and not at.button(key="view_next").disabled
    at.button(key="view_next").click().run()
    assert at.session_state["view_page"] == 2
    at.number_input(key="view_page").set_value(5).run()
    assert at.button(key="view_next").disabled
    assert not at.slider  # no position sliders at "Fit"
    at.segmented_control(key="view_zoom").set_value("200%").run()
    assert [s.key for s in at.slider] == ["view_x", "view_y"]
    no_exception(at)
    ask(at, "How many times did the board meet?")
    no_exception(at)
    assert at.session_state["view_page"] == 3 and at.session_state["view_zoom"] == "200%"  # kept: a highlight to centre on
    assert (at.session_state["view_x"], at.session_state["view_y"]) != (50, 0)  # moved onto the quote
    cite_buttons(at)["Page 3"].click()
    at.run()
    no_exception(at)
    at.button(key="view_prev").click().run()
    assert at.session_state["view_page"] == 2


def test_jump_without_a_highlight_returns_to_fit(tmp_path, samples):
    """A citation whose quote is not on its page opens the whole page, not a stale zoomed window."""
    payload = {"answer": "four times", "cited_pages": [3], "evidence": [{"page": 3, "quote": "a sentence not on the page"}]}
    at = start(live_app(tmp_path, RecordingAPI(payload)), samples)
    at.segmented_control(key="view_zoom").set_value("200%").run()
    ask(at, "How many times did the board meet?")
    no_exception(at)
    assert at.session_state["view_page"] == 3 and at.session_state["view_zoom"] == "Fit"


def test_viewer_renders_while_another_session_asks_and_waits_only_for_the_pdf(tmp_path, samples):
    """v1.0.1: a question holds the PDF lock only while PyMuPDF runs, so the viewer renders while another session's
    question waits on the model. Only a long PDF read (index build, OCR) makes it show the placeholder, keeping
    its place (v1.0.0 skipped the page for the whole of every question)."""
    app = B1App(data_dir=tmp_path / "data")
    at = start(app, samples)
    at.number_input(key="view_page").set_value(4).run()
    with ui.ask_lock(app):  # what another browser session's question does
        at.run()
        no_exception(at)
        assert at.session_state["view_page"] == 4 and len(at.image) == 1
    held, release = threading.Event(), threading.Event()

    def long_pdf_read():
        with app._pdf_lock:
            held.set()
            release.wait(30)

    reader = threading.Thread(target=long_pdf_read)
    reader.start()
    assert held.wait(5)
    try:
        at.number_input(key="view_page").set_value(3).run()  # a page not rendered yet: it needs the PDF
        no_exception(at)
        assert at.session_state["view_page"] == 3 and at.button(key="view_retry") is not None and not at.image
    finally:
        release.set()
        reader.join(10)
    at.button(key="view_retry").click().run()
    no_exception(at)
    assert at.session_state["view_page"] == 3 and len(at.image) == 1


# --- accounting and history ---------------------------------------------------------------------------


def test_a_repeated_live_question_is_a_cached_reply_without_charge(tmp_path, samples):
    """The second identical question is served from the reply cache: no new request, no charge, and it says so."""
    api = RecordingAPI()
    app = live_app(tmp_path, api)
    at = ask(start(app, samples, research=True), "How much did revenue grow?")
    spent = app.spent_usd
    ask(at, "How much did revenue grow?")
    no_exception(at)
    assert len(api.requests) == 1 and app.spent_usd == spent
    assert any("cached reply, no charge" in text for text in texts(at.caption))


def test_only_the_last_turns_are_kept(tmp_path, pdf, monkeypatch):
    """Unit test: a document's thread keeps the last MAX_TURNS turns (agent turns hold zoom images)."""
    class State(dict):
        __getattr__, __setattr__ = dict.get, dict.__setitem__

    monkeypatch.setattr(ui.st, "session_state", State())
    monkeypatch.setattr(ui, "MAX_TURNS", 3)
    monkeypatch.setattr(ui, "rankings", lambda *args: {})
    app = B1App(data_dir=tmp_path / "data")
    document = app.open_document(pdf)
    thread = []
    for i in range(5):
        ui.run_question(app, document, f"question {i} about revenue", "b1", thread)
    assert [turn["question"] for turn in thread] == ["question 2 about revenue", "question 3 about revenue",
                                                     "question 4 about revenue"]


def test_a_stopped_question_says_so_and_progress_is_provisional(tmp_path, pdf):
    """v1.1.0: Stop before the model call sends nothing; the progress text lists steps, never an answer."""
    api = RecordingAPI()
    app = B1App(data_dir=tmp_path / "data", live=True, create=api)
    document = app.open_document(pdf)
    cancel = threading.Event()
    cancel.set()
    turn = ui.run_question(app, document, "How much did revenue grow?", "b1", cancel=cancel)
    assert turn["error"].startswith("Stopped by you") and api.requests == [] and turn["charged"] == 0
    agent_turn = ui.run_question(app, document, "How much did revenue grow?", "agent", cancel=cancel)
    assert agent_turn["answer"].result.aborted.startswith("cancelled") and agent_turn["charged"] == 0
    job = {"workflow": "agent", "started": time.perf_counter(), "cancel": cancel,
           "steps": [{"call": 1, "action": "search_pages"}, {"call": 2, "action": "calculate"}]}
    text = ui.progress_text(job)
    assert "Searched the document, used the calculator" in text and "Stopping" in text and "495" not in text
