"""v1.1.0 behaviour changes (new experimental conditions): C1 quote cap, C2 deadlines and cancellation, C3 feedback
on truncated replies. Interface tests with scripted models and fake clocks; nothing here is a model result."""
import json
import threading
from types import SimpleNamespace

import pytest

from test_agent import WARM, Script, abstain, document, finish, operand, ratio_call, run  # noqa: F401 (fixture)
from test_app import RecordingAPI, make_pdf
from visualdoc import app as app_module
from visualdoc.agent import AgentLimits
from visualdoc.answering import EvidenceQuote
from visualdoc.app import B1App, Cancelled, DeadlineExceeded, with_timeout
from visualdoc.calculator import calculate
from visualdoc.citations import QUOTE_FUZZY_MAX_WORDS, bounded_quote_match, check_grounding, quote_match_score

PAGE = " ".join(f"word{i} value {i * 7}" for i in range(200))


# --- C1: quote cap --------------------------------------------------------------------------------------------


def test_long_quotes_are_verified_only_when_verbatim():
    words = PAGE.split()
    long_verbatim = " ".join(words[10:10 + 3 * QUOTE_FUZZY_MAX_WORDS])
    assert bounded_quote_match(long_verbatim, PAGE)[0] == 1.0  # the exact path is cheap at any length
    long_typo = long_verbatim.replace("word20", "wurd20")
    assert bounded_quote_match(long_typo, PAGE) is None
    short_typo = " ".join(words[10:10 + QUOTE_FUZZY_MAX_WORDS]).replace("word12", "wurd12")
    assert bounded_quote_match(short_typo, PAGE)[0] == quote_match_score(short_typo, PAGE)  # unchanged below the cap
    result = check_grounding("x", [1], [EvidenceQuote(1, long_typo), EvidenceQuote(1, short_typo)], {1: PAGE})
    assert result.long_quotes == (1,) and result.quote_scores[0] == (1, 0.0) and not result.quotes_supported


def test_the_calculator_refuses_a_long_non_verbatim_quote_with_a_fix():
    words = PAGE.split()
    quote = " ".join(words[:60]).replace("word3", "wurd3")
    arguments = {"operands": [{"id": "a", "label": "a", "value": "7", "unit": "USD", "scale": "units", "period": "FY2021",
                               "page": 1, "quote": quote}], "expression": "a", "metric": None}
    result = calculate(arguments, page_texts={1: PAGE}, seen_pages=[1], calculation_id="c1")
    assert result.status == "refused"
    assert any(f"at most {QUOTE_FUZZY_MAX_WORDS} words" in reason for reason in result.reasons)


# --- C2: deadlines and cancellation (agent) -----------------------------------------------------------------------


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_the_agent_stops_at_its_deadline_without_another_call(document):
    clock = Clock()
    script = Script([("search_pages", {"query": "liabilities"})] * 8)
    original = script.__call__

    def slow(**request):
        clock.now += 20.0  # every model call takes 20 s
        return original(**request)

    result = run(document, slow, clock=clock, limits=AgentLimits(max_seconds=45.0))
    # 0 s: call 1; 20 s: call 2; 40 s: 5 s left < min_call_s (3 s)? no -> < finish_reserve (12 s): forced finish
    assert [r["tool_choice"] == "required" for r in script.requests] == [True, True, False]
    assert result.forced_finish and result.aborted is None and clock.now == 60.0


def test_no_call_is_sent_when_the_deadline_has_passed(document):
    clock = Clock()
    script = Script([("search_pages", {"query": "a"}), ("search_pages", {"query": "b"})])

    def slow(**request):
        clock.now += 43.0
        return script(**request)

    result = run(document, slow, clock=clock, limits=AgentLimits(max_seconds=45.0))
    assert len(script.requests) == 1 and result.aborted.startswith("deadline")
    assert result.error.startswith("deadline")


def test_a_timed_out_call_stops_the_episode_and_stays_charged(document):
    class APITimeoutError(Exception):
        pass

    spent, clock = [], Clock()

    def timing_out(**request):
        clock.now += 44.0  # the call used the episode's time before the client gave up
        raise APITimeoutError("Request timed out.")

    timeouts = []
    result = run(document, timing_out, spend_guard=spent.append, clock=clock,
                 create_with_timeout=lambda seconds: timeouts.append(seconds) or timing_out)
    assert result.aborted.startswith("deadline") and len(spent) == 1 and result.cost_upper_usd == pytest.approx(spent[0])
    assert 0 < timeouts[0] <= AgentLimits().max_seconds


def test_an_early_transport_timeout_with_time_left_is_an_api_error(document):
    def failing(**request):
        raise TimeoutError("connect timed out")

    result = run(document, failing)
    assert result.aborted.startswith("api_error")  # the application may still answer with B1


def test_cancellation_before_a_call_and_before_a_tool(document):
    cancel = threading.Event()
    cancel.set()
    script = Script([("search_pages", {"query": "a"})])
    result = run(document, script, cancel=cancel)
    assert script.requests == [] and result.aborted.startswith("cancelled")

    cancel = threading.Event()
    script = Script([("search_pages", {"query": "a"}), ("search_pages", {"query": "b"})])

    def cancel_after_reply(**request):
        reply = script(**request)
        cancel.set()  # the user presses Stop while the model answers
        return reply

    result = run(document, cancel_after_reply, cancel=cancel)
    assert len(script.requests) == 1 and result.aborted.startswith("cancelled")
    assert result.steps[-1].action == "cancelled" and result.searches == 0  # the tool did not run


# --- C3: truncated replies ---------------------------------------------------------------------------------------


def test_a_truncated_reply_gets_actionable_feedback(document):
    script = Script([finish(0.0, [2])])
    calls = {"n": 0}

    def truncated_once(**request):
        calls["n"] += 1
        if calls["n"] == 1:
            call = SimpleNamespace(id="c", type="function", function=SimpleNamespace(name="finish", arguments='{"answer": "...'))
            return SimpleNamespace(model="gpt-6-luna", system_fingerprint=None, usage=None,
                                   choices=[SimpleNamespace(finish_reason="length",
                                                            message=SimpleNamespace(content=None, tool_calls=[call]))])
        return script(**request)

    result = run(document, truncated_once)
    feedback = result.steps[0].output["message"]
    assert result.steps[0].action == "protocol_error" and "cut off at the output limit" in feedback
    assert "at most 30 words" in feedback


# --- C2 in the application -----------------------------------------------------------------------------------


@pytest.fixture
def pdf(tmp_path):
    return make_pdf(tmp_path / "report.pdf")


def test_b1_cancel_and_deadline_send_nothing_and_charge_nothing(tmp_path, pdf, monkeypatch):
    api = RecordingAPI()
    app = B1App(data_dir=tmp_path / "data", live=True, create=api)
    document = app.open_document(pdf)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        app.ask(document, "How much did revenue grow?", cancel=cancel)
    monkeypatch.setattr(app_module, "B1_DEADLINE_S", 0.5)  # less than the 1 s a call needs at least
    with pytest.raises(DeadlineExceeded):
        app.ask(document, "Where did the factory open?")
    assert api.requests == [] and app.spent_usd == 0


def test_the_client_timeout_is_capped_at_the_time_left():
    seen = {}

    class Completions:
        def with_options(self, timeout):
            seen["timeout"] = timeout
            return self

        def create(self, **request):
            return "ok"

    create = Completions().create
    assert with_timeout(create, 12.5)() == "ok" and seen["timeout"] == 12.5
    assert with_timeout(create, 500)() == "ok" and seen["timeout"] == 120  # never above the client's own limit
    plain = RecordingAPI()
    assert with_timeout(plain, 3) is plain  # a test double is returned unchanged


def test_no_b1_fallback_after_the_agent_deadline(tmp_path, pdf, monkeypatch):
    class APITimeoutError(Exception):
        pass

    def timing_out(**request):
        import time
        time.sleep(0.6)  # with the limits below, the call uses up the episode's time
        raise APITimeoutError("Request timed out.")

    app = B1App(data_dir=tmp_path / "data", live=True, create=timing_out)
    app.agent_limits = AgentLimits(max_seconds=1.0, finish_reserve_s=0.5, min_call_s=0.5)
    answer = app.ask_agent(app.open_document(pdf), "How much did revenue grow?")
    assert answer.result.aborted.startswith("deadline") and answer.b1_fallback is None
    assert answer.charged_usd > 0  # the sent call's upper bound stays charged


def test_agent_progress_reports_each_call(tmp_path, pdf):
    seen = []
    app = B1App(data_dir=tmp_path / "data")  # offline placeholder agent: extract_text, then finish
    app.ask_agent(app.open_document(pdf), "How much did revenue grow?", progress=seen.append)
    assert [record["action"] for record in seen] == ["extract_text", "finish"]
