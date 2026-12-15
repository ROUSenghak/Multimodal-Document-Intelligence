"""The conversation layer (src/visualdoc/conversation.py) and its use by the Streamlit UI.

Unit tests and MOCKED API responses only: they test the interface (what is sent, charged, cached, checked and
shown), never model quality. The live check of real replies is the demo rehearsal in demo/README.md.
"""

import json
from decimal import Decimal

import pytest

from test_app import RecordingAPI, make_pdf, mocked_reply
from visualdoc import conversation
from visualdoc.app import B1App

QUOTE = "In this report revenue grew to 495 million dollars."


class ChatAPI:
    """Mocked API that answers each kind of request: rewrite, reply, or a B1 reading (anything else)."""

    def __init__(self, *, standalone="How much did revenue grow according to the report?",
                 reply="Revenue grew to 495 million dollars [p. 1].", b1=None):
        self.standalone, self.reply, self.requests = standalone, reply, []
        self.b1 = b1 or {"answer": "495 million dollars", "cited_pages": [1], "evidence": [{"page": 1, "quote": QUOTE}]}

    def kind(self, request):
        return request["response_format"].get("json_schema", {}).get("name")

    def __call__(self, **request):
        self.requests.append(request)
        kind = self.kind(request)
        if kind == "standalone_question":
            return mocked_reply({"question": self.standalone}, prompt=300, completion=20)
        if kind == "reply":
            return mocked_reply({"reply": self.reply}, prompt=1500, completion=60)
        return mocked_reply(self.b1)

    def of(self, kind):
        return [r for r in self.requests if self.kind(r) == kind]


def text_of(request):
    """Every text part of a request, joined (images excluded)."""
    parts = []
    for message in request["messages"]:
        content = message["content"]
        parts += [content] if isinstance(content, str) else [p["text"] for p in content if p["type"] == "text"]
    return "\n".join(parts)


@pytest.fixture
def pdf(tmp_path):
    return make_pdf(tmp_path / "report.pdf")


# --- the checks ----------------------------------------------------------------------------------------


def check(text, answer="495 million dollars", pages=(1,), sources=(QUOTE,)):
    return conversation.check_reply(text, answer=answer, allowed_pages=list(pages), sources=list(sources))


def test_a_reply_with_evidence_figures_and_cited_pages_passes():
    assert check("Revenue grew to **495 million dollars** [p. 1].") == []
    assert check("It grew to 495 million dollars [p. 1], up from 1,320.5 [pp. 1].",
                 sources=(QUOTE, "Revenue 1,320.5 thousand")) == []


@pytest.mark.parametrize("text, problem", [
    ("Revenue grew to 495 million dollars [p. 2].", "cites pages"),
    ("Revenue grew to 495 million dollars, about 12% more [p. 1].", "figures not in the evidence: 12"),
    ("Revenue grew strongly [p. 1].", "verified figure is missing"),
    ("Revenue grew to 495 million dollars [p. 1]. " + "x" * 3_000, "too long"),
    ("Revenue grew to 495 billion dollars [p. 1].", "scale words not in the evidence: billion"),
    ("Revenue grew to 495 million dollars [p. 1], see www.example.com.", "contains a link"),
    ("Revenue grew to 495 million dollars (p. 7).", "figures not in the evidence: 7"),  # only [p. N] is a citation
], ids=["uncited-page", "invented-figure", "lost-answer", "too-long", "scale-word", "link", "bare-citation"])
def test_a_reply_that_adds_or_loses_facts_is_refused(text, problem):
    problems = check(text)
    assert any(problem in p for p in problems), problems


# Mattel Q4 2024 (demo/README.md): page text holds both years' figures, so a set-of-numbers check alone passes swaps.
MATTEL = ("Net Sales 5,379.5 5,441.2 Gross Margin 50.7% 47.5% Operating Income 541.2 Adjusted EPS 1.62 1.66 1.72 "
          "for 2024 and 2023; net sales decreased 1% and operating cash flow was 670 million")


def mattel(text, answer, question="What were Mattel's net sales for the full year 2024?"):
    return conversation.check_reply(text, answer=answer, allowed_pages=[12], sources=[MATTEL, question],
                                    asked=[question])


@pytest.mark.parametrize("text, answer, question, problem", [
    ("Net sales were $5,379.5 million in 2023 [p. 12].", "$5,379.5 million", None, "5379.5 to 2023"),
    ("Net sales were $5,441.2 million in 2024 and $5,379.5 million in 2023 [p. 12].",
     "2024: $5,379.5 million; 2023: $5,441.2 million", "Compare 2024 and 2023 net sales.", "5441.2 to 2024"),
    ("Net sales were -1% [p. 12].", "1%", "How did 2024 net sales change?", "makes the verified figure negative"),
    ("Net sales increased 1% in 2024 [p. 12].", "Net sales decreased 1%", "How did 2024 net sales change?",
     "reverses the direction"),
    ("Net sales changed by 1% [p. 12].", "-1%", "How did 2024 net sales change?", "drops the sign"),
    ("Net sales were $5,441.2 million in 2024 [p. 12].", "$5,379.5 million (2024)", None, "verified figure is missing"),
    ("Gross margin was 50.7% in 2024 [p. 12].", "50.7%", "What was the 2024 operating margin?",
     "different financial measure: gross margin"),
    ("Gross margin was 50.7% in 2024 [p. 12].", "50.7%", "What was the 2024 adjusted gross margin?",
     "different financial measure: gross margin"),
    ("Net sales were $5,379.5 million in 2024.", "$5,379.5 million", None, "cites no page"),
    ("In 2023, net sales were $5,379.5 million [p. 12].", "$5,379.5 million", None, "5379.5 to 2023"),
    ("Net sales were not $5,379.5 million in 2024 [p. 12].", "$5,379.5 million", None, "negates"),
], ids=["right-value-wrong-year", "years-swapped", "sign-added", "direction-reversed", "sign-dropped", "right-year-wrong-value",
        "metric-swapped", "adjusted-dropped", "no-citation", "year-in-the-other-clause", "negated"])
def test_a_reply_that_misattributes_the_verified_answer_is_refused(text, answer, question, problem):
    problems = mattel(text, answer, question or "What were Mattel's net sales for the full year 2024?")
    assert any(problem in p for p in problems), problems


@pytest.mark.parametrize("text, answer, question", [
    ("Net sales were $5,379.5 million in 2024 [p. 12], down 1% from 2023.", "$5,379.5 million in 2024", None),
    ("Net sales fell 1% [p. 12].", "-1%", "How did 2024 net sales change from 2023?"),
    ("Net sales were 1% lower than in 2023 [p. 12].", "(1%)", "How did 2024 net sales change from 2023?"),
    ("Adjusted earnings per share are guided at $1.66 – $1.72 for 2025 [p. 12].", "$1.66 to $1.72",
     "What is Mattel's 2025 guidance for adjusted EPS?"),
    ("Mattel's 2025 adjusted EPS guidance is $1.66 to $1.72, up from $1.62 in 2024 [p. 12].", "$1.66 to $1.72",
     "What is Mattel's 2025 guidance for adjusted EPS?"),
    ("Q4 2024 operating income was $541.2 million [p. 12].", "541.2", "What was operating income in Q4 2024?"),
    ("Net sales were $5,379.5 million [p. 12]. In 2023 operating cash flow was 670 million.", "$5,379.5 million",
     None),
], ids=["context-year-named-by-question", "minus-as-word", "parentheses-as-word", "range-dash-and-eps-synonym", "comparison-year-in-its-own-clause",
        "quarter-label", "other-sentence-free"])
def test_faithful_replies_still_pass(text, answer, question):
    assert mattel(text, answer, question or "What were Mattel's net sales for the full year 2024?") == []


def test_the_check_is_faithful_to_the_reader_not_to_the_document():
    # The reader's own mistake (the 2023 column for a 2024 question) passes: the layer cannot detect it.
    assert mattel("Net sales were $5,441.2 million in 2024 [p. 12].", "$5,441.2 million") == []
    # Known limits (rules, not understanding): a direction the verified answer does not state, the segment, and
    # the basis (as reported vs constant currency) are not checked.
    assert mattel("Net sales rose to $5,379.5 million in 2024 [p. 12].", "$5,379.5 million") == []
    question = "What share of 2024 net sales came from North America?"
    assert conversation.check_reply("International made up 58.9% of 2024 net sales [p. 19].", answer="58.9%",
                                    allowed_pages=[19], sources=["North America 3,168.1 total 5,379.5 = 58.9%", question],
                                    asked=[question]) == []


def test_rounding_is_accepted_for_decimals_only():
    sources = ("ratio 9.5238",)
    assert check("About 9.52 [p. 1].", answer=9.5238, sources=sources) == []
    assert check("About 10 [p. 1].", answer=9.5238, sources=sources)  # a whole number must match exactly


def test_a_year_is_not_a_verified_figure_and_huge_digit_runs_do_not_crash():
    assert check("Net sales were $5,380 million [p. 1].", answer="$5,380 million in 2024",
                 sources=("Net Sales $5,380 million in 2024",)) == []
    assert check("About 9.52 [p. 1].", answer=9.5238, sources=("9" * 60,))  # refused, not an InvalidOperation


def test_figures_from_a_quote_not_found_on_its_page_are_not_evidence(tmp_path):
    api = ChatAPI(reply="Revenue grew to 495 million dollars, after 480 last year [p. 1].")
    app = B1App(data_dir=tmp_path / "data", live=True, create=api)
    out = conversation.reply(app, document_name="r.pdf", history=[], message="Q", question="Q",
                             answer="495 million dollars", cited=[1], calculation=None, page_texts={1: QUOTE},
                             evidence=[(1, QUOTE, True), (1, "it was 480 the year before", False)])
    assert out["text"] is None and "480" in out["problems"][0]


def test_numbers_ignore_thousands_separators_and_trailing_zeros():
    assert conversation.numbers("$5,379.50 and 5379.5 and 2024") == {Decimal("5379.5"), Decimal("2024")}


# --- calls, spend and cache ------------------------------------------------------------------------------


def test_no_history_or_offline_means_no_rewrite_call(tmp_path):
    api = ChatAPI()
    live = B1App(data_dir=tmp_path / "live", live=True, create=api)
    assert conversation.standalone_question(live, "r.pdf", [], "What about 2023?") == "What about 2023?"
    offline = B1App(data_dir=tmp_path / "off")
    assert conversation.standalone_question(offline, "r.pdf", [("Q", "A")], "What about 2023?") == "What about 2023?"
    assert api.requests == []


def test_rewrite_is_a_text_only_call_charged_to_the_ledger_and_cached(tmp_path):
    api = ChatAPI()
    app = B1App(data_dir=tmp_path / "data", live=True, create=api)
    history = [("How much did revenue grow?", "Revenue grew to 495 million dollars [p. 1].")]
    question = conversation.standalone_question(app, "report.pdf", history, "And why?")
    assert question == api.standalone
    (request,) = api.requests
    assert request["model"] == "gpt-6-luna" and all(isinstance(m["content"], str) for m in request["messages"])
    assert "not evidence" in text_of(request) and "Latest message: And why?" in text_of(request)
    spent = app.spent_usd
    assert 0 < spent < 0.001
    assert conversation.standalone_question(app, "report.pdf", history, "And why?") == question
    assert len(api.requests) == 1 and app.spent_usd == spent  # replayed from the cache, no charge
    logged = [json.loads(line) for line in app.run_log_path.read_text().splitlines()]
    assert [r["kind"] for r in logged if r["record"] == "conversation_call"] == ["rewrite"]


def test_a_spent_session_refuses_before_sending(tmp_path):
    api = ChatAPI()
    app = B1App(data_dir=tmp_path / "data", live=True, create=api, session_ceiling_usd=1e-7)
    with pytest.raises(ValueError):
        conversation.standalone_question(app, "r.pdf", [("Q", "A")], "And then?")
    assert api.requests == [] and app.spent_usd == 0


def test_an_unreadable_rewrite_keeps_the_message(tmp_path):
    def create(**request):
        return mocked_reply("not json")

    app = B1App(data_dir=tmp_path / "data", live=True, create=create)
    assert conversation.standalone_question(app, "r.pdf", [("Q", "A")], "And then?") == "And then?"


def test_a_failed_rewrite_falls_back_to_the_message_and_is_not_cached(tmp_path):
    calls = []

    def create(**request):
        calls.append(request)
        if len(calls) == 1:
            raise type("APIConnectionError", (Exception,), {})("Connection error.")
        return mocked_reply({"question": "Standalone?"})

    app = B1App(data_dir=tmp_path / "data", live=True, create=create)
    assert conversation.standalone_question(app, "r.pdf", [("Q", "A")], "And then?") == "And then?"
    assert conversation.standalone_question(app, "r.pdf", [("Q", "A")], "And then?") == "Standalone?"


def test_the_cache_skips_a_damaged_line(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text('{"key": "a", "value": "x"}\n{"key": "b", "val')
    assert conversation._Cache(path).items == {"a": "x"}


def test_reply_gets_the_evidence_and_is_withheld_when_it_fails_the_check(tmp_path):
    good = ChatAPI()
    app = B1App(data_dir=tmp_path / "a", live=True, create=good)
    kwargs = dict(document_name="report.pdf", history=[], message="How much did revenue grow?",
                  question="How much did revenue grow?", answer="495 million dollars", cited=[1],
                  evidence=[(1, QUOTE, True)], calculation=None, page_texts={1: QUOTE * 3, 2: "other page"})
    out = conversation.reply(app, **kwargs)
    assert out["text"] == good.reply and out["problems"] == []
    sent = text_of(good.requests[0])
    assert QUOTE in sent and "other page" not in sent  # only the cited page's text is given
    bad = ChatAPI(reply="Revenue grew to 495 million dollars, 20% more than last year [p. 1].")
    out = conversation.reply(B1App(data_dir=tmp_path / "b", live=True, create=bad), **kwargs)
    assert out["text"] is None and "figures not in the evidence: 20" in out["problems"][0]


# --- the UI ---------------------------------------------------------------------------------------------

pytest.importorskip("streamlit")
from test_streamlit_app import ask, no_exception, start, texts, thread  # noqa: E402


@pytest.fixture
def samples(pdf):
    return {"Report": (pdf, [])}


def test_follow_up_is_rewritten_before_retrieval_and_the_reader_never_sees_earlier_replies(tmp_path, samples):
    api = ChatAPI()
    app = B1App(data_dir=tmp_path / "data", live=True, create=api)
    at = ask(ask(start(app, samples, chat=True), "How much did revenue grow?"), "And why?")
    no_exception(at)
    first, second = thread(at)
    assert first["standalone"] == "How much did revenue grow?" and second["standalone"] == api.standalone
    assert len(api.of("standalone_question")) == 1  # only the follow-up is rewritten
    readings = [r for r in api.requests if "response_format" in r and api.kind(r) == "b1_answer"]
    assert [r["messages"][1]["content"][0]["text"] for r in readings] == [
        "Question: How much did revenue grow?\n\nPage images:", f"Question: {api.standalone}\n\nPage images:"]
    assert all(api.reply not in text_of(r) for r in readings)  # an earlier reply is never given to the reader
    assert "Revenue grew to 495 million dollars :gray-badge[p. 1]." in texts(at.markdown)
    assert any(f"Question searched: *{api.standalone}*" in t for t in texts(at.markdown))
    assert second["charged"] > second["answer"].charged_usd  # the turn's cost includes both text calls



def test_reply_markdown_badges_only_bracketed_citations():
    from visualdoc.streamlit_app import reply_markdown

    assert reply_markdown("Sales fell [p. 5], 1% lower, to $5,380 [pp. 1, 2].") == (
        "Sales fell :gray-badge[p. 5], 1% lower, to \\$5,380 :gray-badge[pp. 1, 2].")

def test_a_refused_reply_falls_back_to_the_verified_answer_and_says_why(tmp_path, samples):
    api = ChatAPI(reply="Revenue grew to 495 million dollars, beating guidance of 480 [p. 1].")
    at = ask(start(B1App(data_dir=tmp_path / "data", live=True, create=api), samples, chat=True),
             "How much did revenue grow?")
    no_exception(at)
    assert "495 million dollars" in texts(at.markdown)
    assert not any("480" in t for t in texts(at.markdown))
    assert any("figures not in the evidence: 480" in t for t in texts(at.caption))


def test_history_stays_with_its_document(tmp_path, pdf):
    other = make_pdf(tmp_path / "other.pdf", ["cash flow rose sharply", "debt fell", "a plant opened in Turin"])
    api = ChatAPI()
    at = start(B1App(data_dir=tmp_path / "data", live=True, create=api), {"A": (pdf, []), "B": (other, [])}, chat=True)
    ask(at, "How much did revenue grow?")
    at.button(key="doc-B").click().run()
    ask(at, "And why?")
    no_exception(at)
    assert api.of("standalone_question") == []  # B has no history: nothing to rewrite from A's conversation


def test_chat_off_and_offline_make_no_extra_calls(tmp_path, samples):
    api = RecordingAPI()
    at = ask(ask(start(B1App(data_dir=tmp_path / "data", live=True, create=api), samples, chat=False),
                 "How much did revenue grow?"), "And why?")
    no_exception(at)
    assert len(api.requests) == 2 and all("response_format" in r and "b1" in json.dumps(r["response_format"])
                                          for r in api.requests)
    offline = ask(ask(start(B1App(data_dir=tmp_path / "off"), samples, chat=True), "How much did revenue grow?"),
                  "And why?")
    no_exception(offline)
    assert [t["standalone"] for t in thread(offline)] == ["How much did revenue grow?", "And why?"]


def test_live_mode_without_a_key_starts_offline_and_says_why(tmp_path, monkeypatch):
    from visualdoc import streamlit_app as ui

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("VISUALDOC_LIVE", "1")
    monkeypatch.setenv("VISUALDOC_DEVICE", "off")
    monkeypatch.setenv("VISUALDOC_DEMO_DATA_DIR", str(tmp_path / "data"))
    ui.get_app.clear()
    try:
        app = ui.get_app()
        assert not app.live and "OPENAI_API_KEY" in app.startup_problem
    finally:
        ui.get_app.clear()


@pytest.mark.parametrize("error, says", [
    (type("AuthenticationError", (Exception,), {"status_code": 401})("Incorrect API key"), "rejected the API key"),
    (type("NotFoundError", (Exception,), {"status_code": 404})("model_not_found"), "is not available"),
    (type("RateLimitError", (Exception,), {"status_code": 429})("insufficient_quota"), "rate limit"),
    (type("APIConnectionError", (Exception,), {})("Connection error."), "could not reach"),
    (TimeoutError("read timed out"), "did not answer in time"),
    (RuntimeError("something else"), "The model call failed (something else)"),
])
def test_api_failures_are_explained_in_plain_words(error, says):
    from visualdoc import streamlit_app as ui

    assert says in ui.plain_failure(error)


def test_new_conversation_clears_only_this_documents_history(tmp_path, pdf):
    other = make_pdf(tmp_path / "other.pdf", ["cash flow rose sharply", "debt fell"])
    at = start(B1App(data_dir=tmp_path / "data"), {"A": (pdf, []), "B": (other, [])})
    ask(at, "How much did revenue grow?")
    at.button(key="doc-B").click().run()
    ask(at, "Did debt fall?")
    at.button(key="new_chat").click().run()
    no_exception(at)
    assert sorted(len(t) for t in at.session_state["threads"].values()) == [0, 1]
    assert at.button(key="new_chat").disabled  # nothing left to clear


def test_stop_during_the_rewrite_keeps_the_reader_from_being_called(tmp_path, pdf):
    import threading

    from visualdoc import streamlit_app as ui

    api = ChatAPI()
    app = B1App(data_dir=tmp_path / "data", live=True, create=api)
    cancel = threading.Event()
    cancel.set()
    turn = ui.run_question(app, app.open_document(pdf), "And why?", "b1", history=[("Q", "A")], chat=True,
                           cancel=cancel)
    assert [api.kind(r) for r in api.requests] == ["standalone_question"]
    assert turn["error"].startswith("Stopped by you") and "stays charged" in turn["charge_note"]
