"""A bounded tool-using reader for one PDF: the optional agent mode of VisualDoc v1.0.

B1 reads the 4 best-ranked pages once. The agent starts from the same 4 pages (E10's
warm start) and may, one tool per model call, search for other pages, read them, read a
page's text, zoom into a region, or ask a deterministic calculator to do arithmetic,
before it calls ``finish`` with B1's answer schema (plus a ``calculation_id``).

    question ──► B1's top 4 pages (warm start)
             ──► [model chooses one tool] ──► tool result (+ images) ──► … ≤ 8 model calls
             ──► finish: answer, cited pages, verbatim quotes, calculation id
             ──► validation: cited pages seen? calculation exists, succeeded, equals the answer?

What E10 measured, and what this design keeps from it (``experiments/frozen/e10``):

- searching with its own queries raised the evidence the reader saw (recall 0.726 → 0.866);
- the loop must be bounded and must explain every refused step to the model;
- it broke questions B1 answered (over-exploration, a different reading), and on two
  10-Ks it turned abstentions into wrong ratios. So the agent is an **optional** mode,
  B1 stays the default, and arithmetic is done by ``calculator``, not by the model.

Hard limits (``AgentLimits``) are enforced in code, never left to the prompt: model
calls, distinct page images, zooms, text extractions, calculations, a per-episode cost
cap checked **before** every call with an upper bound that cannot undercount, and a
wall-clock limit. The last call forces ``finish``.

The model is called through ``create``, any callable with the signature of
``openai.OpenAI().chat.completions.create``; nothing here reads a credential. The page
access (images, text, search, zoom) comes from an ``AgentDocument``, so the loop is tested
with scripted fake models and no network.
"""

import base64
import copy
import json
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace
from decimal import Decimal, InvalidOperation
from typing import Any, Protocol

from .answering import B1_SCHEMA, LUNA_PROFILE, NOT_ANSWERABLE, EvidenceQuote, parse_profiled_reply, png_size
from .calculator import CALCULATE_PARAMETERS, calculate
from .citations import check_citations, check_grounding, period_column_check
from .tools import ToolInputError, ZoomResult, page_text_result

AGENT_PROMPT_VERSION = "v1-agent-1"  # unchanged in v1.1.0: only error-path feedback (C3) differs
AGENT_MAX_OUTPUT_TOKENS = 1_000  # B1's 800 plus room for the calculator's operands and quotes
CACHED_INPUT_USD_PER_1M = 0.01  # gpt-6-luna cached-input price, as used by E10's cost accounting
PER_MESSAGE_FRAMING_BOUND = 64  # tokens per message: E10's bound, never exceeded in 899 billed calls
# Prompt tokens the largest single tool step can add: 6,000 characters of page text (one token per byte at most)
# plus its header and budget line, more than 4 page images (4 x 1,382) or one 1,536 x 1,536 zoom (2,764).
# Before each non-final call, the episode keeps enough budget for this call AND a finish this much larger.
FINISH_RESERVE_TOKENS = 7_000


@dataclass(frozen=True)
class AgentLimits:
    max_calls: int = 8  # model calls per episode; the last one is a forced finish
    max_pages: int = 12  # distinct page images shown, the 4 warm-start pages included
    max_read: int = 4  # pages per read_pages call
    max_zooms: int = 4
    max_texts: int = 4
    max_calculations: int = 4
    search_k: int = 8  # results returned by search_pages
    warm_pages: int = 4  # B1's k
    episode_cap_usd: float = 0.03  # worst-case cost of one episode, checked before each call
    # v1.1.0, condition C2: a wall-clock deadline for the whole episode (v1.0.x: 300 s, checked only between calls).
    # Each model call's client timeout is capped at the time left; below finish_reserve_s the next call is the forced
    # finish; below min_call_s no call is sent and the episode stops on the deadline.
    max_seconds: float = 45.0
    finish_reserve_s: float = 12.0
    min_call_s: float = 3.0

    def __post_init__(self):
        for name in ("max_calls", "max_pages", "max_read", "max_zooms", "max_texts", "max_calculations", "search_k",
                     "warm_pages"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_calls < 2:
            raise ValueError("max_calls must allow at least one tool step and a finish")
        if self.warm_pages > self.max_pages:
            raise ValueError("the warm start cannot exceed the page budget")
        if not 0 < self.episode_cap_usd < float("inf") or not 0 < self.max_seconds < float("inf"):
            raise ValueError("the episode cost cap and time limit must be positive and finite")
        if not 0 <= self.min_call_s <= self.finish_reserve_s <= self.max_seconds:
            raise ValueError("need 0 <= min_call_s <= finish_reserve_s <= max_seconds")


AGENT_SYSTEM_PROMPT = """You answer questions about a single PDF document, usually a financial report, using only what the document shows.
You work in steps. At every step you must call exactly one tool.

You start with the 4 pages that a search engine ranked highest for the question. They may not contain all the evidence.

Tools:
- search_pages(query): ranks every page of the document by similarity to your query and returns the best page numbers,
  with scores relative to the best result. It does not show the pages. Write a short query with words likely printed on
  the evidence page: a statement or table title, a line item, a heading, a year. Search for each part of a multi-part
  question separately.
- read_pages(pages): shows up to 4 page images, each preceded by [Page N].
- extract_text(page): returns the text of one page (its text layer, or OCR for a scanned page). OCR can misread digits.
- zoom_region(page, box): shows a region of a page at a higher resolution. box = [x0, y0, x1, y1] as fractions of the
  page image's width and height, with (0, 0) at the top-left corner. Use it when small print is hard to read.
- calculate(...): does arithmetic exactly. Give each operand with its value exactly as printed, its unit, scale and
  reporting period, the page and a short verbatim quote that contains the value. Use a named metric when one fits the
  question; otherwise give an expression over the operand ids. The calculator refuses operands it cannot find on their
  page and inconsistent units, currencies, scales or periods, and says why.
- finish(answer, cited_pages, evidence, calculation_id): your final answer.

How to work:
- If the pages you have already seen contain the answer and no arithmetic is needed, call finish at once.
- Never do arithmetic yourself. When the answer is computed from numbers (a sum, difference, ratio, margin, change or
  conversion), call calculate, then finish with its calculation_id; the answer must equal the calculator's result.
- Each tool result reports your remaining budget. Your last step must be finish.

Rules for finish:
  "answer": the shortest complete answer. Use a number (integer or decimal) when the answer is a number,
            and a JSON list when several items are asked for. If the document does not contain what is needed,
            use exactly the string "Not answerable".
  "cited_pages": the page numbers N of pages you have seen (read, zoomed or extracted) that support the answer
                 ([] if "Not answerable").
  "evidence": for each cited page, one short passage copied verbatim from that page (at most 30 words)
              that supports the answer ([] if "Not answerable").
  "calculation_id": the id returned by calculate when the answer is a computed number; otherwise null.

Do not use knowledge outside the document. Do not guess."""

FINISH_SCHEMA = copy.deepcopy(B1_SCHEMA)
FINISH_SCHEMA["properties"]["calculation_id"] = {"type": ["string", "null"]}
FINISH_SCHEMA["required"] = [*B1_SCHEMA["required"], "calculation_id"]


def _function(name: str, description: str, parameters: dict) -> dict:
    return {"type": "function", "function": {"name": name, "strict": True, "description": description,
                                             "parameters": parameters}}


def agent_tools(limits: AgentLimits = AgentLimits()) -> list[dict]:
    """The six tools, as Chat Completions function definitions in strict mode."""
    integer = {"type": "integer"}
    return [
        _function("search_pages", "Rank every page of the document by similarity to a short query. Returns page numbers "
                  "and relative scores, not images.",
                  {"type": "object", "additionalProperties": False, "required": ["query"],
                   "properties": {"query": {"type": "string", "description": "A short, specific search query."}}}),
        _function("read_pages", f"Show up to {limits.max_read} page images, each preceded by [Page N].",
                  {"type": "object", "additionalProperties": False, "required": ["pages"],
                   "properties": {"pages": {"type": "array", "items": integer,
                                            "description": f"1-based page numbers, at most {limits.max_read}."}}}),
        _function("extract_text", "Return the text of one page: its text layer, or OCR for a scanned page.",
                  {"type": "object", "additionalProperties": False, "required": ["page"],
                   "properties": {"page": integer}}),
        _function("zoom_region", "Show a region of one page at a higher resolution, rendered from the PDF.",
                  {"type": "object", "additionalProperties": False, "required": ["page", "box"],
                   "properties": {"page": integer,
                                  "box": {"type": "array", "items": {"type": "number"},
                                          "description": "[x0, y0, x1, y1] as fractions (0-1) of the page image's width "
                                                         "and height; (0, 0) is the top-left corner."}}}),
        _function("calculate", "Exact arithmetic over operands quoted from the document, after checking their "
                  "provenance, units, currencies, scales and periods.", CALCULATE_PARAMETERS),
        _function("finish", "Give the final answer. This ends the episode.", FINISH_SCHEMA),
    ]


class AgentDocument(Protocol):
    """Page access for one document: what the tools may read."""

    page_count: int

    def page_png(self, page: int) -> bytes: ...  # the 768-px page image B1's reader sees

    def page_texts(self) -> Mapping[int, str]: ...  # every page's pipeline text (native, or OCR below 30 words)

    def ocr_pages(self) -> frozenset[int]: ...

    def search(self, query: str) -> tuple[list[tuple[int, float]], str, str | None]: ...  # ranking, retriever, fallback reason

    def zoom(self, page: int, box: Any) -> ZoomResult: ...


class BudgetRefused(Exception):
    """Raised by a spend guard when the next call's upper bound would break a session or request ceiling."""


@dataclass(frozen=True)
class AgentStep:
    call: int
    action: str
    inputs: dict[str, Any]
    output: dict[str, Any]
    usd_upper: float
    usd_observed: float
    latency_s: float


@dataclass(frozen=True)
class AgentResult:
    question: str
    prompt_version: str
    limits: AgentLimits
    retriever: str
    retrieval_fallback_reason: str | None
    warm_pages: list[int]
    answer: Any
    cited_pages: list[int]
    evidence: list[dict[str, Any]]
    calculation_id: str | None
    calculations: dict[str, dict[str, Any]]
    pages_seen: list[int]  # every page seen in any form, in order
    pages_viewed: list[int]  # page images shown
    pages_text: list[int]  # pages whose text was extracted
    zooms: list[dict[str, Any]]
    steps: list[AgentStep]
    calls: int
    searches: int
    forced_finish: bool
    error: str | None  # no valid final answer (parse or validation error on the forced call, API failure, budget)
    aborted: str | None  # "api_error: ...", "budget: ...": the episode stopped before a finish
    warnings: list[str]  # shown to the user; never used to change the answer
    citations: dict[str, Any]
    grounding: dict[str, Any]
    cost_upper_usd: float
    cost_observed_usd: float
    latency_s: float
    served_models: list[str]
    zoom_images: dict[str, bytes] = field(default_factory=dict, repr=False)  # sha256 -> PNG, for display only

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result.pop("zoom_images")
        result["steps"] = [asdict(step) for step in self.steps]
        return result


# --- cost bound -----------------------------------------------------------------------------------------


def _image_tokens_of_part(part: Mapping[str, Any]) -> int:
    png = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
    return LUNA_PROFILE.image_tokens(*png_size(png))


def prompt_token_bound(request: Mapping[str, Any]) -> int:
    """An upper bound on the prompt tokens of a multi-turn tool request (E10's rule).

    Text and JSON count one token per UTF-8 byte (o200k_base is byte-level BPE, so a text never
    needs more tokens than bytes), images count exactly (the E8 measurement), and each message
    adds 64 tokens of framing. It overestimates by design: it is a ceiling, not an estimate.
    """
    total = len(json.dumps(request.get("tools", [])).encode())
    for message in request["messages"]:
        total += PER_MESSAGE_FRAMING_BOUND
        content = message.get("content")
        if isinstance(content, str):
            total += len(content.encode())
        elif isinstance(content, list):
            for part in content:
                total += _image_tokens_of_part(part) if part["type"] == "image_url" else len(part["text"].encode())
        for call in message.get("tool_calls") or []:
            total += len(call["function"]["name"].encode()) + len(call["function"]["arguments"].encode())
    return total


def upper_cost_usd(prompt_bound: int, max_output_tokens: int = AGENT_MAX_OUTPUT_TOKENS) -> float:
    return (prompt_bound * LUNA_PROFILE.usd_per_1m_input + max_output_tokens * LUNA_PROFILE.usd_per_1m_output) / 1e6


def observed_cost_usd(prompt: int | None, cached: int | None, completion: int | None) -> float:
    if prompt is None or completion is None:
        return 0.0
    cached = cached or 0
    return (max(0, prompt - cached) * LUNA_PROFILE.usd_per_1m_input + cached * CACHED_INPUT_USD_PER_1M
            + completion * LUNA_PROFILE.usd_per_1m_output) / 1e6


# --- helpers --------------------------------------------------------------------------------------------


def _image_part(png: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode("ascii"),
                                               "detail": "high"}}


def _tool_call_dict(call: Any) -> dict:
    return {"id": call.id, "type": "function", "function": {"name": call.function.name, "arguments": call.function.arguments}}


_NUMBER = re.compile(r"^\(?\s*[-+−]?\s*[$€£¥]?\s*([0-9][0-9,]*(?:\.[0-9]+)?|\.[0-9]+)\s*\)?\s*(%?)$")


def answer_decimal(answer: Any) -> tuple[Decimal, int, bool] | None:
    """(value, decimals shown, is_percent) for a numeric answer; None for anything else (text, lists)."""
    if isinstance(answer, bool):
        return None
    if isinstance(answer, (int, float)):
        text = repr(answer) if isinstance(answer, float) else str(answer)
    elif isinstance(answer, str):
        text = answer.strip()
    else:
        return None
    match = _NUMBER.match(text)
    if not match:
        return None
    digits, percent = match.group(1).replace(",", ""), bool(match.group(2))
    try:
        value = Decimal(digits)
    except InvalidOperation:
        return None
    negative = text.startswith("(") and text.endswith(")") or "-" in text[: text.find(digits[0])] or "−" in text
    decimals = len(digits.split(".", 1)[1]) if "." in digits else 0
    return (-value if negative else value), decimals, percent


def answer_matches_result(answer: Any, result: str, unit: str | None) -> bool:
    """True when a numeric answer equals the calculator's result to the answer's own precision.

    "0.198" matches 0.19795 (3 decimals shown); "19.8%" matches a ratio 0.198 or a percent 19.8.
    """
    parsed = answer_decimal(answer)
    if parsed is None:
        return False
    value, decimals, percent = parsed
    target = Decimal(result)
    tolerance = Decimal(5) * Decimal(10) ** -(decimals + 1)
    if percent:  # "19.8%" is a ratio of 0.198 or a percent of 19.8, never anything else
        candidates = [target * 100] if unit == "ratio" else [target] if unit == "percent" else []
    else:
        candidates = [target, target / 100] if unit == "percent" else [target]
    return any(abs(value - candidate) <= tolerance for candidate in candidates)


# --- the loop -------------------------------------------------------------------------------------------


class _Episode:
    """Mutable state of one episode. ``run_agent`` is the only entry point."""

    def __init__(self, question: str, document: AgentDocument, limits: AgentLimits, warm: list[int]):
        self.question, self.document, self.limits = question, document, limits
        self.viewed: list[int] = list(warm)
        self.text_pages: list[int] = []
        self.zoomed: list[int] = []
        self.zooms: list[dict[str, Any]] = []
        self.zoom_images: dict[str, bytes] = {}
        self.searched: dict[str, list[int]] = {}
        self.calculations: dict[str, Any] = {}
        self.steps: list[AgentStep] = []

    @property
    def seen(self) -> list[int]:
        return list(dict.fromkeys([*self.viewed, *self.zoomed, *self.text_pages]))

    def budget_line(self, calls_used: int) -> str:
        calls_left = self.limits.max_calls - calls_used
        pages_left = self.limits.max_pages - len(self.viewed)
        extras = (f"zooms {self.limits.max_zooms - len(self.zooms)}, text extractions "
                  f"{self.limits.max_texts - len(self.text_pages)}, calculations "
                  f"{self.limits.max_calculations - len(self.calculations)}")
        if calls_left <= 1:
            return f"Budget: your next step must be finish. Pages you may still read: {pages_left}; {extras}."
        return (f"Budget: {calls_left} steps left, the last of which must be finish. Pages you may still read: "
                f"{pages_left}; {extras}.")

    # Each handler returns (result text for the model, images to show [(label, png)], trace output).

    def search_pages(self, args: Mapping[str, Any]):
        text = str(args.get("query", "")).strip()
        key = " ".join(text.lower().split())
        if not text or len(text) > 300:
            return "Error: the query must be 1-300 characters.", [], {"error": "invalid query"}
        if key in self.searched:
            return f'Already searched "{text}"; see the earlier result.', [], {"repeat": True}
        ranking, retriever, fallback = self.document.search(text)
        top = ranking[: self.limits.search_k]
        self.searched[key] = [page for page, _ in top]
        if not top:
            return f'No result for "{text}".', [], {"retriever": retriever, "results": []}
        best = top[0][1] if top[0][1] else 1.0
        seen = set(self.seen)
        shown = ", ".join(f"p.{page} ({score / best:.2f}{', seen' if page in seen else ''})" for page, score in top)
        kind = "visual search" if retriever == "visual" else "text search (BM25)"
        note = f" ({kind}: {fallback})" if fallback else f" ({kind})"
        return (f'Results for "{text}", best first (score relative to the best){note}: {shown}.', [],
                {"retriever": retriever, "fallback_reason": fallback, "results": [p for p, _ in top],
                 "scores": [round(float(s), 6) for _, s in top]})

    def read_pages(self, args: Mapping[str, Any]):
        pages = args.get("pages")
        if not isinstance(pages, list) or not pages or not all(isinstance(p, int) and not isinstance(p, bool) for p in pages):
            return "Error: pages must be a non-empty list of page numbers.", [], {"error": "invalid pages"}
        count = self.document.page_count
        unknown = [p for p in pages if not 1 <= p <= count]
        already = [p for p in pages if p in self.viewed]
        wanted = list(dict.fromkeys(p for p in pages if 1 <= p <= count and p not in self.viewed))
        notes = []
        if len(wanted) > self.limits.max_read:
            notes.append(f"only the first {self.limits.max_read} new pages are shown")
            wanted = wanted[: self.limits.max_read]
        room = self.limits.max_pages - len(self.viewed)
        if len(wanted) > room:
            notes.append(f"the page budget allows only {room} more")
            wanted = wanted[:room]
        if unknown:
            notes.append(f"pages {unknown} do not exist (the document has {count} pages)")
        if already:
            notes.append(f"pages {already} are already in view")
        self.viewed += wanted
        head = f"Showing pages {wanted} below." if wanted else "No new page to show."
        text = " ".join([head] + [n[0].upper() + n[1:] + "." for n in notes])
        images = [(f"[Page {p}]", self.document.page_png(p)) for p in wanted]
        return text, images, {"requested": pages, "shown": wanted}

    def extract_text(self, args: Mapping[str, Any]):
        page = args.get("page")
        if isinstance(page, bool) or not isinstance(page, int) or not 1 <= page <= self.document.page_count:
            return (f"Error: page must be a page number from 1 to {self.document.page_count}.", [],
                    {"error": "invalid page"})
        if page in self.text_pages:
            return f"The text of page {page} was already extracted above.", [], {"repeat": True, "page": page}
        if len(self.text_pages) >= self.limits.max_texts:
            return "Error: the text-extraction budget is used up.", [], {"error": "budget", "page": page}
        texts = self.document.page_texts()
        result = page_text_result(page, texts.get(page, ""), ocr_used=page in self.document.ocr_pages())
        self.text_pages.append(page)
        return result.tool_text(), [], result.describe()

    def zoom_region(self, args: Mapping[str, Any]):
        page = args.get("page")
        if isinstance(page, bool) or not isinstance(page, int) or not 1 <= page <= self.document.page_count:
            return (f"Error: page must be a page number from 1 to {self.document.page_count}.", [],
                    {"error": "invalid page"})
        if len(self.zooms) >= self.limits.max_zooms:
            return "Error: the zoom budget is used up.", [], {"error": "budget", "page": page}
        try:
            zoom = self.document.zoom(page, args.get("box"))
        except ToolInputError as error:
            return f"Error: {error}.", [], {"error": str(error), "page": page}
        described = zoom.describe()
        self.zooms.append(described)
        self.zoom_images[zoom.sha256] = zoom.png
        if page not in self.zoomed:
            self.zoomed.append(page)
        x0, y0, x1, y1 = zoom.box
        label = f"[Page {page}, region x {x0:.2f}-{x1:.2f}, y {y0:.2f}-{y1:.2f}, {zoom.zoom_factor:.1f}x]"
        return f"Showing the region below: {label}.", [(label, zoom.png)], described

    def calculate(self, args: Mapping[str, Any]):
        if len(self.calculations) >= self.limits.max_calculations:
            return "Error: the calculation budget is used up.", [], {"error": "budget"}
        calculation_id = f"c{len(self.calculations) + 1}"
        result = calculate(args, page_texts=self.document.page_texts(), seen_pages=self.seen,
                           calculation_id=calculation_id)
        self.calculations[calculation_id] = result
        return result.tool_text(), [], result.to_dict()

    def validate_finish(self, answer: Any, cited: list[int], calculation_id: str | None,
                        evidence: list[Any] = ()) -> str | None:
        """None if the finish is acceptable; otherwise the reason, shown to the model."""
        unseen = [page for page in cited if page not in self.seen]
        if unseen:
            return f"cited_pages {unseen} were not seen in this episode; cite only pages you have read, zoomed or extracted"
        stray = sorted({item.page for item in evidence} - set(cited))
        if stray:
            return f"evidence pages {stray} are not in cited_pages; give one quote per cited page"
        if calculation_id is None:
            return None
        if answer == NOT_ANSWERABLE:
            return 'a "Not answerable" answer cannot have a calculation_id'
        calc = self.calculations.get(calculation_id)
        if calc is None:
            return f"calculation_id {calculation_id!r} does not exist (known: {sorted(self.calculations) or 'none'})"
        if calc.status != "ok":
            return f"calculation {calculation_id} was refused, so it cannot support an answer"
        if not answer_matches_result(answer, calc.result, calc.unit):
            return (f"the answer {answer!r} does not equal calculation {calculation_id}'s result {calc.result} "
                    f"({calc.unit}) to the precision shown; give the calculator's result, rounded if needed")
        missing = sorted({operand.page for operand in calc.operands} - set(cited))
        if missing:
            return f"cited_pages must include the pages of the calculation's operands: add {missing}"
        return None


def run_agent(
    question: str,
    document: AgentDocument,
    create: Callable[..., Any],
    *,
    warm_pages: list[int],
    retriever: str,
    retrieval_fallback_reason: str | None = None,
    limits: AgentLimits = AgentLimits(),
    max_usd: float | None = None,
    spend_guard: Callable[[float], None] = lambda upper: None,
    on_call: Callable[[dict[str, Any]], None] = lambda record: None,
    clock: Callable[[], float] = time.monotonic,
    cancel: Any = None,
    create_with_timeout: Callable[[float], Callable[..., Any]] | None = None,
) -> AgentResult:
    """Run one bounded episode and return its answer, checks and full trace.

    ``spend_guard(upper)`` is called before every model call with that call's worst-case cost;
    it raises ``BudgetRefused`` to stop the episode. ``on_call(record)`` receives one record per
    model call (request summary, usage, action) for the run log. API errors stop the episode and
    are reported in ``aborted``; the trace so far is kept.

    v1.1.0 (condition C2): ``cancel`` (anything with ``is_set()``, e.g. a ``threading.Event``) is checked before
    every model call and every tool; ``create_with_timeout(seconds)`` returns a ``create`` whose client timeout is
    at most ``seconds`` (the time left before the deadline). A call already sent stays charged.
    """
    if not str(question).strip():
        raise ValueError("the question is empty")
    warm = list(dict.fromkeys(int(page) for page in warm_pages))[: limits.warm_pages]
    if not warm or not all(1 <= page <= document.page_count for page in warm):
        raise ValueError("the warm start needs 1 to 4 existing pages")
    started = clock()
    # The episode's cap: its own limit, or less when the caller has less left (e.g. the session's remaining budget).
    cap = limits.episode_cap_usd if max_usd is None else min(limits.episode_cap_usd, max_usd)
    tools = agent_tools(limits)
    tool_names = [tool["function"]["name"] for tool in tools]
    force_finish = {"type": "function", "function": {"name": "finish"}}
    params = {"model": LUNA_PROFILE.model, "max_completion_tokens": AGENT_MAX_OUTPUT_TOKENS,
              **dict(LUNA_PROFILE.request_params), "parallel_tool_calls": False}
    episode = _Episode(question, document, limits, warm)
    kind = "visual search engine" if retriever == "visual" else "text search engine (BM25)"
    header = (f"Question: {question}\n\nThe document has {document.page_count} pages. The {len(warm)} pages the {kind} "
              f"ranked highest for the question are shown below, best first.\n\nPage images:")
    content: list[dict] = [{"type": "text", "text": header}]
    for page in warm:
        content += [{"type": "text", "text": f"[Page {page}]"}, _image_part(document.page_png(page))]
    content.append({"type": "text", "text": episode.budget_line(0)})
    messages: list[dict] = [{"role": "system", "content": AGENT_SYSTEM_PROMPT}, {"role": "user", "content": content}]

    final: dict[str, Any] = {"answer": "", "cited_pages": [], "evidence": [], "calculation_id": None,
                             "error": "no finish call"}
    cost_upper = cost_observed = 0.0
    served: list[str] = []
    aborted = None
    forced = False
    for call_index in range(1, limits.max_calls + 1):
        if cancel is not None and cancel.is_set():
            aborted = "cancelled: stopped by the user"
            break
        remaining = limits.max_seconds - (clock() - started)
        if remaining < limits.min_call_s:
            aborted = f"deadline: the episode's {limits.max_seconds:.0f} s were used up"
            break
        forced = call_index == limits.max_calls or remaining < limits.finish_reserve_s
        request = {**params, "messages": messages, "tools": tools, "tool_choice": force_finish if forced else "required"}
        bound = prompt_token_bound(request)
        upper = upper_cost_usd(bound)
        # Force finish now if this step plus a later finish (after the largest possible step) could break the cap,
        # or if a later request could overflow the context window.
        reserve = bound + FINISH_RESERVE_TOKENS
        if not forced and (cost_upper + upper + upper_cost_usd(reserve) > cap
                           or reserve + AGENT_MAX_OUTPUT_TOKENS > LUNA_PROFILE.context_tokens):
            forced = True
            request["tool_choice"] = force_finish
        if bound + AGENT_MAX_OUTPUT_TOKENS > LUNA_PROFILE.context_tokens:
            aborted = f"context: the next request could need {bound:,} prompt tokens"
            break
        if cost_upper + upper > cap:
            aborted = f"budget: the next call (≤ ${upper:.6f}) would exceed the episode's budget ${cap:.6f}"
            break
        try:
            spend_guard(upper)
        except BudgetRefused as error:
            aborted = f"budget: {error}"
            break
        record: dict[str, Any] = {"call": call_index, "forced_finish": forced, "prompt_bound": bound,
                                  "cost_upper_usd": round(upper, 9)}
        call_started = time.perf_counter()
        try:
            send = create_with_timeout(remaining) if create_with_timeout is not None else create
            response = send(**request)
        except Exception as error:  # the trace is kept; the caller decides on a fallback
            cost_upper += upper
            # The deadline, not the error's type, decides: an early transport timeout with time left is an API error
            # (the caller may still answer with B1); a call that used up the episode's time is the deadline.
            timed_out = limits.max_seconds - (clock() - started) < limits.min_call_s
            record.update(status="timeout" if timed_out else "api_error", error=f"{type(error).__name__}: {str(error)[:300]}",
                          latency_s=round(time.perf_counter() - call_started, 3))
            on_call(record)
            episode.steps.append(AgentStep(call_index, record["status"], {}, {"error": record["error"]}, round(upper, 9),
                                           0.0, record["latency_s"]))
            aborted = (f"deadline: the model call did not return within the episode's {limits.max_seconds:.0f} s"
                       if timed_out else f"api_error: {record['error']}")
            break
        latency = round(time.perf_counter() - call_started, 3)
        choices = list(getattr(response, "choices", None) or [])
        choice = choices[0] if choices else SimpleNamespace(finish_reason="no_choice",
                                                            message=SimpleNamespace(content="", tool_calls=None))
        usage = getattr(response, "usage", None)
        details = getattr(usage, "prompt_tokens_details", None) if usage is not None else None
        prompt_tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None
        completion_tokens = getattr(usage, "completion_tokens", None) if usage is not None else None
        cached = (getattr(details, "cached_tokens", 0) or 0) if details is not None else 0
        observed = observed_cost_usd(prompt_tokens, cached, completion_tokens)
        cost_upper += upper
        cost_observed += observed
        served_model = getattr(response, "model", None)
        if served_model and served_model not in served:
            served.append(served_model)
        calls = list(getattr(choice.message, "tool_calls", None) or [])
        record.update(status="ok", latency_s=latency, served_model=served_model,
                      system_fingerprint=getattr(response, "system_fingerprint", None),
                      finish_reason=choice.finish_reason, prompt_tokens=prompt_tokens,
                      cached_prompt_tokens=cached, completion_tokens=completion_tokens,
                      observed_usd=round(observed, 9), tool_calls=[_tool_call_dict(c) for c in calls])

        def step(action: str, inputs: dict, output: dict) -> None:
            episode.steps.append(AgentStep(call_index, action, inputs, output, round(upper, 9), round(observed, 9), latency))
            record["action"] = action
            on_call(record)

        # Exactly one tool call per step is the protocol; anything else costs the step.
        if len(calls) != 1 or choice.finish_reason == "length":
            if choice.finish_reason == "length":  # v1.1.0, condition C3: say why, and how to avoid it
                result = (f"Your reply was cut off at the output limit ({AGENT_MAX_OUTPUT_TOKENS} tokens) before the tool "
                          "call was complete. Call exactly one tool with short arguments: quotes of at most 30 words, "
                          "without runs of dots or table filler.")
            else:
                result = "Protocol error: call exactly one tool."
            result += "" if forced else " " + episode.budget_line(call_index)
            messages = messages + [{"role": "assistant", "content": choice.message.content or ""},
                                   {"role": "user", "content": result}]
            step("protocol_error", {"tool_calls": len(calls), "finish_reason": choice.finish_reason}, {"message": result})
            if forced:
                final = {**final, "error": "the forced final call did not return a finish"}
                break
            continue
        call = calls[0]
        name, raw = call.function.name, call.function.arguments
        messages = messages + [{"role": "assistant", "content": None, "tool_calls": [_tool_call_dict(call)]}]
        images: list[tuple[str, bytes]] = []
        try:
            args = json.loads(raw)
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except (ValueError, RecursionError) as error:
            args = None
            result, action, output = f"Error: the arguments are not valid JSON ({error}).", "invalid_arguments", {}
        if args is not None and name == "finish":
            answer, cited, evidence = "", [], []
            extra = sorted(set(args) - {"answer", "cited_pages", "evidence", "calculation_id"})
            calculation_id = args.get("calculation_id")
            if calculation_id is not None and not isinstance(calculation_id, str):
                calculation_id, error = None, "calculation_id must be a string or null"
            else:
                core = {key: args[key] for key in ("answer", "cited_pages", "evidence") if key in args}
                answer, cited, evidence, error = parse_profiled_reply(json.dumps(core), "b1")
                if extra:
                    error = f"unexpected fields {extra}"
                if error is None:
                    error = episode.validate_finish(answer, cited, calculation_id, evidence)
            if error is None or forced:  # on the forced call an invalid finish is kept, with its error
                final = {"answer": answer, "cited_pages": cited,
                         "evidence": [{"page": item.page, "quote": item.quote} for item in evidence],
                         "calculation_id": calculation_id, "error": error}
                step("finish", {"arguments": args}, {"error": error})
                break
            result, action, output = f"finish was rejected: {error}. Fix it and call finish again.", "finish_rejected", {"error": error}
        elif args is not None and cancel is not None and cancel.is_set():  # stop before running the tool
            aborted = "cancelled: stopped by the user"
            step("cancelled", {"arguments": args}, {"message": "stopped by the user"})
            break
        elif args is not None and name in ("search_pages", "read_pages", "extract_text", "zoom_region", "calculate"):
            try:
                result, images, output = getattr(episode, name)(args)
                action = name if "error" not in output else f"{name}_invalid"
            except Exception as error:  # a malformed argument the schema did not stop, or a tool failure: costs the step
                result = f"Error: {name} failed on these arguments ({type(error).__name__}: {str(error)[:200]})."
                images, output, action = [], {"error": f"{type(error).__name__}: {error}"[:300]}, f"{name}_error"
        elif args is not None:
            result, action, output = f"Error: unknown tool {name!r}. Use one of {tool_names}.", "unknown_tool", {"name": name}
        result = result + " " + episode.budget_line(call_index)
        messages = messages + [{"role": "tool", "tool_call_id": call.id, "content": result}]
        if images:  # Chat Completions tool messages carry text only: the images follow in a user message
            parts: list[dict] = []
            for label, png in images:
                parts += [{"type": "text", "text": label}, _image_part(png)]
            messages = messages + [{"role": "user", "content": parts}]
        step(action, {"arguments": args} if args is not None else {"raw": raw[:500]},
             {**output, "message": result[:2_000], "images": [label for label, _ in images]})
        if forced:  # the final call was not a finish: stop, never buy another forced call
            final = {**final, "error": "the forced final call did not return a finish"}
            break

    if aborted is not None:
        final = {**final, "error": aborted}
    answer, cited = final["answer"], final["cited_pages"]
    page_texts = document.page_texts()
    evidence_items = [EvidenceQuote(item["page"], item["quote"]) for item in final["evidence"]]
    citations = check_citations(answer, cited, episode.seen)
    grounding = check_grounding(answer, cited, evidence_items, page_texts,
                                derived_numbers=final["calculation_id"] is not None)
    warnings = []
    if final["error"] is None and final["calculation_id"] is None and grounding.numeric_support is False:
        warnings.append("the answer's number does not appear on the cited pages and was not computed by the calculator")
    if any(page in document.ocr_pages() for page in cited):
        warnings.append("a cited page is scanned: its text comes from OCR and may contain errors")
    if final["calculation_id"] is not None and final["calculation_id"] in episode.calculations:
        if episode.calculations[final["calculation_id"]].mode == "expression":
            warnings.append("the formula was written by the model: check that it matches the intended definition")
    # v1.2.0, condition C4 (a warning, never a change of answer): a value read from another period's column.
    if final["error"] is None and answer != NOT_ANSWERABLE:
        calc = episode.calculations.get(final["calculation_id"]) if final["calculation_id"] else None
        if calc is None:
            hit = period_column_check(question, answer, {page: page_texts.get(page, "") for page in cited},
                                      page_texts.values())
            if hit:
                warnings.append(f"the answer's number is printed in the {hit[1]} column of p.{hit[2]}, but the question "
                                f"asks about {hit[0]}: check the period")
        else:
            for operand in calc.operands:
                hit = period_column_check(operand.period, operand.value, {operand.page: page_texts.get(operand.page, "")},
                                          page_texts.values())
                if hit:
                    warnings.append(f"operand {operand.id} ({operand.value}) is printed in the {hit[1]} column of "
                                    f"p.{hit[2]}, but its period is given as {operand.period}: check the period")
    citation_dict = asdict(citations)
    citation_dict.update(all_supplied=citations.all_supplied, ok=citations.ok)
    grounding_dict = asdict(grounding)
    grounding_dict.update(quotes_supported=grounding.quotes_supported, ok=grounding.ok)
    return AgentResult(
        question=question,
        prompt_version=AGENT_PROMPT_VERSION,
        limits=limits,
        retriever=retriever,
        retrieval_fallback_reason=retrieval_fallback_reason,
        warm_pages=warm,
        answer=answer,
        cited_pages=list(cited),
        evidence=final["evidence"],
        calculation_id=final["calculation_id"],
        calculations={key: value.to_dict() for key, value in episode.calculations.items()},
        pages_seen=episode.seen,
        pages_viewed=list(episode.viewed),
        pages_text=list(episode.text_pages),
        zooms=list(episode.zooms),
        steps=list(episode.steps),
        calls=len(episode.steps),
        searches=sum(1 for s in episode.steps if s.action == "search_pages"),
        forced_finish=forced and any(s.action == "finish" for s in episode.steps),
        error=final["error"],
        aborted=aborted,
        warnings=warnings,
        citations=citation_dict,
        grounding=grounding_dict,
        cost_upper_usd=round(cost_upper, 9),
        cost_observed_usd=round(cost_observed, 9),
        latency_s=round(clock() - started, 3),
        served_models=served,
        zoom_images=dict(episode.zoom_images),
    )
