"""The bounded agent loop, driven by SCRIPTED fake models (interface tests: nothing here is a model result).

The document is a small generated financial report, so the tools (page images, text, zoom,
calculator provenance) run for real; only the model is scripted.
"""

import json
from types import SimpleNamespace

import pymupdf
import pytest

from visualdoc.agent import (
    AGENT_MAX_OUTPUT_TOKENS,
    FINISH_SCHEMA,
    AgentLimits,
    BudgetRefused,
    agent_tools,
    answer_decimal,
    answer_matches_result,
    prompt_token_bound,
    run_agent,
    upper_cost_usd,
)
from visualdoc.answering import B1_SCHEMA, NOT_ANSWERABLE
from visualdoc.documents import extract_pages, render_pages
from visualdoc.tools import zoom_region

PAGES = [
    "Annual report 2021. Our company sells widgets in seven countries. " * 4,
    "CONSOLIDATED BALANCE SHEETS (in millions) Total liabilities 41,190 Total equity 18,078 "
    "Long-term debt 6,692 Current portion of long-term debt 799. " * 2,
    "CONSOLIDATED STATEMENTS OF INCOME (in millions) Net sales 192,052 Net income 5,007 "
    "Operating income 6,708. " * 2,
    "Risk factors. Competition and currency movements may affect results in future years. " * 4,
    "Employees. We employed 288,000 people at year end in our warehouses and offices. " * 4,
    "Notes to the financial statements: leases, taxes, commitments and contingencies. " * 4,
]
WARM = [1, 2, 4, 5]


class Document:
    """An AgentDocument over a real PDF; search returns a fixed ranking (no encoder needed)."""

    def __init__(self, path, ocr=frozenset()):
        self.path = path
        self.texts = {page.page: page.text for page in extract_pages(path)}
        self.page_count = len(self.texts)
        self._ocr = frozenset(ocr)
        self.searches = []

    def page_png(self, page):
        return render_pages(self.path, [page])[page]

    def page_texts(self):
        return self.texts

    def ocr_pages(self):
        return self._ocr

    def search(self, query):
        self.searches.append(query)
        order = [3, 6, 2, 1, 4, 5]
        return [(page, 10.0 - index) for index, page in enumerate(order)], "visual", None

    def zoom(self, page, box):
        return zoom_region(self.path, page, box)


@pytest.fixture
def document(tmp_path):
    pdf = pymupdf.open()
    for text in PAGES:
        pdf.new_page(width=612, height=792).insert_textbox((50, 50, 560, 740), text, fontsize=11)
    path = tmp_path / "report.pdf"
    pdf.save(path)
    pdf.close()
    return Document(path)


class Script:
    """Returns the scripted tool calls in order; a forced finish returns ``on_forced`` (default: an abstention)."""

    def __init__(self, steps, *, on_forced=None, usage=True):
        self.steps, self.on_forced, self.usage, self.requests = list(steps), on_forced, usage, []

    def __call__(self, **request):
        self.requests.append(request)
        if request["tool_choice"] != "required":
            name, args = self.on_forced or self._next_finish() or ("finish", abstain())
        else:
            step = self.steps.pop(0)
            if step is None:
                return self._response(None, None, content="The answer is 42.")
            name, args = step
        return self._response(name, args, request=request)

    def _next_finish(self):
        return self.steps.pop(0) if self.steps and self.steps[0] and self.steps[0][0] == "finish" else None

    def _response(self, name, args, content=None, request=None):
        calls = None if name is None else [SimpleNamespace(
            id=f"call_{len(self.requests)}", type="function",
            function=SimpleNamespace(name=name, arguments=args if isinstance(args, str) else json.dumps(args)))]
        # A plausible billed count: a quarter of the byte bound (English text is ~4 bytes per token).
        usage = SimpleNamespace(prompt_tokens=prompt_token_bound(request) // 4 if request else 100, completion_tokens=60,
                                prompt_tokens_details=SimpleNamespace(cached_tokens=0)) if self.usage else None
        return SimpleNamespace(model="gpt-6-luna", system_fingerprint=None, usage=usage,
                               choices=[SimpleNamespace(finish_reason="tool_calls" if calls else "stop",
                                                        message=SimpleNamespace(content=content, tool_calls=calls))])


def abstain():
    return {"answer": NOT_ANSWERABLE, "cited_pages": [], "evidence": [], "calculation_id": None}


def finish(answer, pages, quote="Total liabilities 41,190", calculation_id=None):
    return ("finish", {"answer": answer, "cited_pages": pages, "evidence": [{"page": p, "quote": quote} for p in pages],
                       "calculation_id": calculation_id})


def operand(id_, label, value, page, quote, unit="USD", scale="millions", period="FY2021"):
    return {"id": id_, "label": label, "value": value, "unit": unit, "scale": scale, "period": period, "page": page,
            "quote": quote}


def ratio_call(expression="liabilities / equity", decimals=3):
    return ("calculate", {
        "operands": [operand("liabilities", "Total liabilities", "41,190", 2, "Total liabilities 41,190"),
                     operand("equity", "Total equity", "18,078", 2, "Total equity 18,078")],
        "expression": expression, "metric": None, "roles": None, "output_scale": None, "decimals": decimals})


def run(document, script, **options):
    return run_agent("What is the liabilities-to-equity ratio in FY2021?", document, script,
                     warm_pages=options.pop("warm", WARM), retriever="visual", **options)


def actions(result):
    return [step.action for step in result.steps]


# --- contract --------------------------------------------------------------------------------------------


def test_six_strict_tools_and_finish_extends_b1s_schema():
    tools = agent_tools()
    assert [tool["function"]["name"] for tool in tools] == [
        "search_pages", "read_pages", "extract_text", "zoom_region", "calculate", "finish"]
    assert all(tool["function"]["strict"] for tool in tools)

    def strict(schema):  # every object closed, every property required (OpenAI strict mode)
        if isinstance(schema, dict):
            if schema.get("type") == "object" or (isinstance(schema.get("type"), list) and "object" in schema["type"]):
                assert schema.get("additionalProperties") is False and set(schema["required"]) == set(schema["properties"])
            for value in schema.values():
                strict(value)
        elif isinstance(schema, list):
            for value in schema:
                strict(value)
    for tool in tools:
        strict(tool["function"]["parameters"])
    assert FINISH_SCHEMA["properties"]["answer"] == B1_SCHEMA["properties"]["answer"]
    assert "calculation_id" not in B1_SCHEMA["properties"]  # B1's own schema is untouched


def test_limits_are_validated():
    with pytest.raises(ValueError):
        AgentLimits(max_calls=1)
    with pytest.raises(ValueError):
        AgentLimits(warm_pages=5, max_pages=4)
    with pytest.raises(ValueError):
        AgentLimits(episode_cap_usd=0)


@pytest.mark.parametrize("answer, expected", [
    (0.198, (0.198, 3, False)), ("0.198", (0.198, 3, False)), ("19.8%", (19.8, 1, True)), (41190, (41190, 0, False)),
    ("41,190", (41190, 0, False)), ("(1,234)", (-1234, 0, False)), ("-2.5", (-2.5, 1, False)), ("$1,234.50", (1234.5, 2, False)),
    ("about 4", None), ([1, 2], None), (True, None), (NOT_ANSWERABLE, None),
])
def test_numeric_answers_are_parsed_with_their_precision(answer, expected):
    parsed = answer_decimal(answer)
    if expected is None:
        assert parsed is None
    else:
        value, decimals, percent = parsed
        assert (float(value), decimals, percent) == expected


def test_answer_must_equal_the_calculation_to_its_own_precision():
    assert answer_matches_result("2.278", "2.278404690784378", "ratio")
    assert answer_matches_result(2.28, "2.278404690784378", "ratio")
    assert not answer_matches_result("2.27", "2.278404690784378", "ratio")
    assert answer_matches_result("227.8%", "2.278404690784378", "ratio")  # a ratio given as a percent
    assert answer_matches_result("0.198", "19.8", "percent")  # a percent given as a fraction
    assert not answer_matches_result("Not answerable", "1", "ratio")


# --- the loop ------------------------------------------------------------------------------------------


def test_finish_at_once_uses_only_the_warm_start(document):
    script = Script([finish(41190, [2])])
    result = run(document, script)
    assert result.answer == 41190 and result.error is None and result.calls == 1
    assert result.pages_seen == WARM and result.citations["ok"] and result.grounding["numeric_support"] is True
    first = script.requests[0]
    assert first["tool_choice"] == "required" and first["parallel_tool_calls"] is False
    assert first["temperature"] == 0 and first["reasoning_effort"] == "none"
    assert first["max_completion_tokens"] == AGENT_MAX_OUTPUT_TOKENS
    assert [p["text"] for p in first["messages"][1]["content"] if p["type"] == "text"][1:5] == [f"[Page {p}]" for p in WARM]


def test_search_read_extract_zoom_calculate_finish(document):
    script = Script([
        ("search_pages", {"query": "consolidated statements of income"}),
        ("read_pages", {"pages": [3]}),
        ("extract_text", {"page": 2}),
        ("zoom_region", {"page": 2, "box": [0, 0, 1, 0.3]}),
        ratio_call(),
        finish("2.278", [2], calculation_id="c1"),
    ])
    result = run(document, script)
    assert actions(result) == ["search_pages", "read_pages", "extract_text", "zoom_region", "calculate", "finish"]
    assert result.error is None and result.answer == "2.278" and result.calculation_id == "c1"
    assert result.calculations["c1"]["status"] == "ok" and result.calculations["c1"]["result"] == "2.278"
    assert result.pages_viewed == [*WARM, 3] and result.pages_text == [2] and result.zooms[0]["page"] == 2
    assert result.zooms[0]["sha256"] in result.zoom_images
    assert document.searches == ["consolidated statements of income"]
    assert result.grounding["derived_numbers"] is True  # a computed answer is not required to appear verbatim
    assert any("written by the model" in warning for warning in result.warnings)  # expression mode is flagged
    # Images follow their tool message in a user message (Chat Completions tool messages carry text only).
    read_request = script.requests[2]["messages"]
    assert read_request[-2]["role"] == "tool" and read_request[-1]["role"] == "user"
    assert any(part["type"] == "image_url" for part in read_request[-1]["content"])
    # Every step is in the trace with its cost bound; the bound is never below the (fake) billed cost.
    assert all(step.usd_upper >= step.usd_observed > 0 for step in result.steps)
    assert result.cost_upper_usd >= result.cost_observed_usd > 0
    json.dumps(result.to_dict())  # the trace is JSON-safe (no image bytes)
    assert "zoom_images" not in result.to_dict()


def test_finish_is_rejected_until_it_matches_the_calculation_and_cites_its_pages(document):
    script = Script([
        ratio_call(),
        finish("2.5", [2], calculation_id="c1"),  # wrong number
        finish("2.278", [1], quote="Annual report 2021.", calculation_id="c1"),  # operand page 2 not cited
        finish("2.278", [2], calculation_id="c9"),  # unknown calculation
        finish(NOT_ANSWERABLE, [], calculation_id="c1"),  # an abstention with a calculation (B1 parse error first)
        finish("2.278", [2], calculation_id="c1"),
    ])
    result = run(document, script)
    assert actions(result) == ["calculate", "finish_rejected", "finish_rejected", "finish_rejected", "finish_rejected", "finish"]
    messages = [step.output["error"] for step in result.steps if step.action == "finish_rejected"]
    assert "does not equal" in messages[0] and "add [2]" in messages[1] and "does not exist" in messages[2]
    assert result.error is None and result.answer == "2.278"


def test_a_refused_calculation_cannot_support_an_answer(document):
    bad = ("calculate", {"operands": [operand("liabilities", "Total liabilities", "41,999", 2, "Total liabilities 41,190"),
                                      operand("equity", "Total equity", "18,078", 2, "Total equity 18,078")],
                         "expression": "liabilities / equity", "metric": None, "roles": None, "output_scale": None,
                         "decimals": 3})
    script = Script([bad, finish("2.3", [2], calculation_id="c1"), finish(NOT_ANSWERABLE, [])])
    result = run(document, script)
    assert result.calculations["c1"]["status"] == "refused"
    assert "REFUSED" in result.steps[0].output["message"]
    assert "was refused" in result.steps[1].output["error"] and result.answer == NOT_ANSWERABLE


def test_calculator_provenance_needs_a_page_seen_in_the_episode(document):
    unseen = ("calculate", {"operands": [operand("sales", "Net sales", "192,052", 3, "Net sales 192,052"),
                                         operand("income", "Net income", "5,007", 3, "Net income 5,007")],
                            "expression": "income / sales", "metric": None, "roles": None, "output_scale": None,
                            "decimals": 4})
    result = run(document, Script([unseen, ("extract_text", {"page": 3}), unseen, finish("0.0261", [3], "Net income 5,007",
                                                                                      calculation_id="c2")]))
    assert result.calculations["c1"]["status"] == "refused" and result.calculations["c2"]["status"] == "ok"
    assert result.error is None and result.pages_seen == [*WARM, 3]  # an extracted page counts as seen


def test_citing_a_page_never_seen_is_rejected(document):
    result = run(document, Script([finish(5007, [3], "Net income 5,007"), finish(41190, [2])]))
    assert actions(result) == ["finish_rejected", "finish"] and "were not seen" in result.steps[0].output["error"]


def test_invalid_calls_cost_a_step_and_are_explained(document):
    script = Script([
        ("read_pages", '{"pages": "seven"'),  # malformed JSON
        ("summarise", {"page": 1}),  # unknown tool
        None,  # no tool call
        ("read_pages", {"pages": [0, 99]}),  # pages that do not exist
        ("extract_text", {"page": 42}),
        ("zoom_region", {"page": 2, "box": [0.5, 0.5, 0.51, 0.9]}),  # too small
        ("search_pages", {"query": ""}),
        finish(41190, [2]),
    ])
    result = run(document, script, limits=AgentLimits(max_calls=10))
    assert actions(result) == ["invalid_arguments", "unknown_tool", "protocol_error", "read_pages", "extract_text_invalid",
                               "zoom_region_invalid", "search_pages_invalid", "finish"]
    assert "do not exist" in result.steps[3].output["message"] and "too small" in result.steps[5].output["message"]
    assert result.error is None


def test_repeats_and_budgets_are_enforced(document):
    script = Script([
        ("search_pages", {"query": "Balance sheet"}), ("search_pages", {"query": "  balance   SHEET "}),
        ("read_pages", {"pages": [3, 6, 1]}),  # page 1 already in view; 3 and 6 shown
        ("extract_text", {"page": 3}), ("extract_text", {"page": 3}),
        ("zoom_region", {"page": 3, "box": [0, 0, 1, 1]}), ("zoom_region", {"page": 3, "box": [0, 0, 1, 1]}),
        finish(41190, [2]),
    ])
    limits = AgentLimits(max_calls=10, max_pages=6, max_zooms=1)
    result = run(document, script, limits=limits)
    assert result.steps[1].output.get("repeat") and len(document.searches) == 1
    assert result.steps[2].output["shown"] == [3, 6] and "already in view" in result.steps[2].output["message"]
    assert result.steps[4].output.get("repeat")
    assert result.steps[6].output["error"] == "budget" and len(result.zooms) == 1
    assert "Pages you may still read: 0" in result.steps[2].output["message"]  # 4 warm + 2 = the 6-page budget


def test_the_last_call_forces_finish(document):
    script = Script([("search_pages", {"query": f"query {i}"}) for i in range(7)], on_forced=finish(41190, [2]))
    result = run(document, script)
    assert result.calls == 8 and result.forced_finish and script.requests[-1]["tool_choice"]["function"]["name"] == "finish"
    assert result.answer == 41190 and result.error is None


def test_an_invalid_forced_finish_is_kept_as_an_error(document):
    script = Script([("search_pages", {"query": f"q{i}"}) for i in range(7)],
                    on_forced=("finish", {"answer": NOT_ANSWERABLE, "cited_pages": [2], "evidence": [], "calculation_id": None}))
    result = run(document, script)
    assert result.forced_finish and result.error is not None and "Not answerable" in result.error


def test_the_episode_cap_forces_finish_or_stops_before_any_call(document):
    first = upper_cost_usd(prompt_token_bound({"messages": [], "tools": agent_tools()}))
    script = Script([("search_pages", {"query": "x"})], on_forced=finish(41190, [2]))
    result = run(document, script, limits=AgentLimits(episode_cap_usd=0.0001))
    assert script.requests == [] and result.aborted.startswith("budget") and result.error == result.aborted
    assert first < 0.03
    # A cap that pays for one call but not for a call plus a later finish: the first call is a forced finish.
    probe = Script([finish(41190, [2])])
    run(document, probe)
    one_call = upper_cost_usd(prompt_token_bound(probe.requests[0]))
    script = Script([("search_pages", {"query": "x"})], on_forced=finish(41190, [2]))
    result = run(document, script, limits=AgentLimits(episode_cap_usd=one_call * 1.5))
    assert len(script.requests) == 1 and script.requests[0]["tool_choice"] != "required" and result.answer == 41190


def test_the_spend_guard_and_api_errors_stop_the_episode_with_its_trace(document):
    def refuse(upper):
        raise BudgetRefused("session ceiling")
    script = Script([finish(41190, [2])])
    result = run(document, script, spend_guard=refuse)
    assert script.requests == [] and result.aborted == "budget: session ceiling"

    calls = []

    def failing(**request):
        calls.append(request)
        if len(calls) == 2:
            raise TimeoutError("mock transport interruption")
        return Script([("search_pages", {"query": "income"})])(**request)
    records = []
    result = run(document, failing, on_call=records.append)
    assert result.aborted.startswith("api_error: TimeoutError") and actions(result) == ["search_pages", "api_error"]
    assert [record["status"] for record in records] == ["ok", "api_error"] and result.error == result.aborted


def test_the_time_limit_forces_finish(document):
    """Near the deadline the next call is the forced finish (v1.1.0, C2: when less than finish_reserve_s is left;
    v1.0.x forced it only once 300 s had passed, and still sent it)."""
    ticks = iter([0, 0, 40, 40, 40, 40])  # 5 s left: below the 12 s finish reserve, above the 3 s minimum
    script = Script([("search_pages", {"query": "x"}), finish(41190, [2])])
    result = run(document, script, clock=lambda: next(ticks, 40))
    assert result.calls == 2 and script.requests[1]["tool_choice"] != "required" and result.forced_finish


def test_past_the_deadline_no_call_is_sent(document):
    """v1.1.0, C2: v1.0.x sent a forced finish even after its time limit; now the episode stops on the deadline."""
    ticks = iter([0, 0, 400])
    script = Script([("search_pages", {"query": "x"}), finish(41190, [2])])
    result = run(document, script, clock=lambda: next(ticks, 400))
    assert result.calls == 1 and result.aborted.startswith("deadline") and len(script.requests) == 1


def test_ocr_citations_and_unsupported_numbers_are_flagged(document):
    document._ocr = frozenset({2})
    result = run(document, Script([finish(41000, [2])]))
    assert any("OCR" in warning for warning in result.warnings)
    assert any("does not appear on the cited pages" in warning for warning in result.warnings)


def test_warm_start_is_validated(document):
    with pytest.raises(ValueError):
        run(document, Script([]), warm=[0])
    with pytest.raises(ValueError):
        run_agent(" ", document, Script([]), warm_pages=[1], retriever="visual")
    result = run(document, Script([finish(41190, [2])]), warm=[2, 2, 1, 3, 4, 5])
    assert result.warm_pages == [2, 1, 3, 4]


# --- regressions from the independent review (2026-11-27) ----------------------------------------------------


def test_a_percent_answer_is_compared_on_the_right_scale():
    assert not answer_matches_result("0.2%", "0.198", "ratio")  # 0.198 is 19.8 %, not 0.2 %
    assert answer_matches_result("19.8%", "0.198", "ratio")
    assert not answer_matches_result("5%", "5", "USD")  # a % sign never matches an amount
    assert answer_matches_result("19.8%", "19.8", "percent") and answer_matches_result("0.198", "19.8", "percent")


def test_negative_operands_must_be_printed_negative(document):
    invented = ("calculate", {"operands": [operand("liabilities", "Total liabilities", "-41,190", 2, "Total liabilities 41,190"),
                                           operand("equity", "Total equity", "18,078", 2, "Total equity 18,078")],
                              "expression": "liabilities + equity", "metric": None, "roles": None, "output_scale": None,
                              "decimals": None})
    result = run(document, Script([invented, finish(41190, [2])]))
    calc = result.calculations["c1"]
    assert calc["status"] == "refused" and any("the value is negative" in reason for reason in calc["reasons"])


def test_a_quote_cannot_borrow_a_number_from_another_line(document):
    doctored = ("calculate", {"operands": [
        operand("liabilities", "Total liabilities", "6,692", 2, "Total liabilities 6,692 Total equity 18,078"),
        operand("equity", "Total equity", "18,078", 2, "Total equity 18,078")],
        "expression": "liabilities / equity", "metric": None, "roles": None, "output_scale": None, "decimals": 3})
    result = run(document, Script([doctored, finish(41190, [2])]))
    calc = result.calculations["c1"]
    assert calc["status"] == "refused" and any("does not contain 6,692" in reason for reason in calc["reasons"])


def test_a_calculation_must_use_an_operand(document):
    literal = ("calculate", {"operands": [operand("equity", "Total equity", "18,078", 2, "Total equity 18,078")],
                             "expression": "123456 * 7", "metric": None, "roles": None, "output_scale": None, "decimals": None})
    result = run(document, Script([literal, finish(41190, [2])]))
    assert result.calculations["c1"]["status"] == "refused"


def test_evidence_must_be_on_cited_pages(document):
    stray = ("finish", {"answer": 41190, "cited_pages": [2], "calculation_id": None,
                        "evidence": [{"page": 2, "quote": "Total liabilities 41,190"}, {"page": 1, "quote": "Annual report 2021."}]})
    result = run(document, Script([stray, finish(41190, [2])]))
    assert actions(result) == ["finish_rejected", "finish"] and "not in cited_pages" in result.steps[0].output["error"]


def test_a_forced_call_that_is_not_a_finish_ends_the_episode(document):
    script = Script([("search_pages", {"query": f"q{i}"}) for i in range(7)], on_forced=("search_pages", {"query": "again"}))
    result = run(document, script)
    assert result.calls == 8 and len(script.requests) == 8 and "did not return a finish" in result.error


def test_tool_failures_and_empty_replies_cost_a_step_not_the_episode(document):
    class Exploding(Document):
        def zoom(self, page, box):
            raise MemoryError("render failed")
    exploding = Exploding(document.path)
    script = Script([("zoom_region", {"page": 2, "box": [0, 0, 1, 1]}), ("extract_text", {"page": 2}), finish(41190, [2])])
    result = run(exploding, script)
    assert actions(result) == ["zoom_region_error", "extract_text", "finish"] and result.error is None

    def empty(**request):
        return SimpleNamespace(model="gpt-6-luna", system_fingerprint=None, usage=None, choices=[])
    result = run(document, empty, limits=AgentLimits(max_calls=2))
    assert actions(result) == ["protocol_error", "protocol_error"] and result.error is not None


def test_an_external_budget_caps_the_episode(document):
    script = Script([finish(41190, [2])])
    result = run(document, script, max_usd=0.00001)
    assert script.requests == [] and result.aborted.startswith("budget")
