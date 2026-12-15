"""Conversation layer of the product UI: follow-up questions and natural replies around the unchanged readers.

Not a measured system. B1 and the agent (and their prompts, schemas and checks) are used exactly as
evaluated; this module only changes what goes in and how the result is worded:

    user message ──► standalone question (one text call, only when earlier turns exist)
                 ──► B1 or agent, unchanged: retrieval, page images, citations, calculator
                 ──► reply (one text call): the verified answer in plain language
                 ──► check: every figure in the reply occurs in the evidence and every [p. N] is a cited page;
                     otherwise the UI shows the verified answer as it is

Earlier replies are context for wording and for resolving "it" or "that year". They are never evidence:
the reader sees only the standalone question, and the reply's figures are checked against the quotes, the
cited pages' text and the calculation, not against the conversation. Offline, neither call is made.

Both calls go through the app's own spend ledger (`B1App._send_live`: upper bound charged before sending)
under the per-request and session ceilings, and their replies are cached on disk like B1's.
"""
from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Sequence

from .answering import LUNA_PROFILE, NOT_ANSWERABLE, check_profiled_request

CONVERSATION_VERSION = "chat-v1.1"  # v1.1: stricter check_reply (signs, years, measures, citations)
HISTORY_TURNS = 3  # earlier exchanges given to either call
HISTORY_CHARS = 800  # per earlier message
PAGE_TEXT_CHARS = 6_000  # per cited page given to the reply call (the agent's extract_text cap)
MAX_PAGES = 8  # the agent may cite more pages than B1's four
REWRITE_MAX_TOKENS = 200
REPLY_MAX_TOKENS = 700
CALL_TIMEOUT_S = 20.0
MAX_REPLY_CHARS = 3_000

REWRITE_PROMPT = """You help a user ask questions about one financial document.
Rewrite the user's latest message as one standalone question that can be understood without the conversation.
Resolve references such as "it", "they", "that year", "the same metric" or "the company" from the earlier messages.
Keep the user's intent, metric and periods. Do not add figures or answers from earlier replies, and do not answer.
If the latest message is already standalone, return it unchanged.
Return a JSON object: {"question": "<the standalone question>"}"""

REPLY_PROMPT = """You are VisualDoc, an assistant that answers questions about one financial document.
A document reader has already answered the question from the page images.
Write the reply the user will read.

Rules:
- Lead with the answer. One or two sentences for a simple fact; short paragraphs, a list or a small Markdown table
  only when the question asks for a summary, a comparison or an explanation.
- Use only the verified answer, the quotes, the calculation and the page text below. Earlier messages are
  context for wording only: they are not evidence.
- Keep the verified answer's value, unit and period. If the page text suggests it concerns another period,
  segment or measure than the user asked about, say so plainly.
- Copy every figure exactly as it is written in the evidence. Do not convert units, round, or compute new numbers.
- Cite pages inline as [p. N], using only the pages listed under "Cited pages".
- If the answer comes from the calculation, say that it was calculated and from which figures.
- If no quote was found on its page, say the figure could not be confirmed in the page text.
- No preamble such as "Based on the document", no closing offer, no repetition.
Return a JSON object: {"reply": "<Markdown reply>"}"""


def _schema(name: str, key: str) -> dict[str, Any]:
    return {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": {
        "type": "object", "additionalProperties": False, "required": [key],
        "properties": {key: {"type": "string"}}}}}


def _request(system: str, user: str, name: str, key: str, max_tokens: int) -> dict[str, Any]:
    return {"model": LUNA_PROFILE.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": _schema(name, key), "max_completion_tokens": max_tokens,
            **dict(LUNA_PROFILE.request_params)}


def _history_text(history: Sequence[tuple[str, str]]) -> str:
    lines = []
    for user, assistant in list(history)[-HISTORY_TURNS:]:
        lines += [f"User: {user[:HISTORY_CHARS]}", f"Assistant: {assistant[:HISTORY_CHARS]}"]
    return "\n".join(lines)


# --- calls ------------------------------------------------------------------------------------------


class _Cache:
    """Replies by request hash in one JSONL file: a repeated conversation costs nothing and replays the same text."""

    def __init__(self, path: Path):
        self.path, self.items = path, {}
        if path.is_file():
            for line in path.read_text().splitlines():
                try:
                    record = json.loads(line)
                    self.items[record["key"]] = record["value"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue  # a line cut short by a crash costs one cache entry, not the app

    def put(self, key: str, value: Any) -> None:
        self.items[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as handle:
            handle.write(json.dumps({"key": key, "value": value}) + "\n")


def _cache(app: Any) -> _Cache:
    # One cache per app (and so per live/offline data dir), created on first use.
    if "_conversation_cache" not in app.__dict__:
        app.__dict__["_conversation_cache"] = _Cache(Path(app.data_dir) / f"conversation_{LUNA_PROFILE.model}.jsonl")
    return app.__dict__["_conversation_cache"]


def call(app: Any, request: dict[str, Any], key: str, *, kind: str) -> tuple[str | None, bool]:
    """One text call under the app's ceilings: (the JSON field ``key``, or None if unparseable; cache hit).

    API and network errors propagate; a refused budget raises ValueError before anything is sent.
    """
    fingerprint = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    cache = _cache(app)
    if fingerprint in cache.items:
        return cache.items[fingerprint], True
    remaining = round(app.session_ceiling_usd - app.spent_usd, 9)
    if remaining <= 0:
        raise ValueError("the session spend ceiling is reached; no call made")
    check_profiled_request(request, profile=LUNA_PROFILE, max_cost_usd=min(app.per_request_ceiling_usd, remaining))
    response = app._send_live(_timeout=CALL_TIMEOUT_S, **request)  # charges the upper bound and logs the attempt
    choice = response.choices[0]
    try:
        value = json.loads(choice.message.content or "")[key]
        value = value.strip() if isinstance(value, str) and choice.finish_reason == "stop" else None
    except (json.JSONDecodeError, KeyError, TypeError):
        value = None
    app._log({"record": "conversation_call", "kind": kind, "version": CONVERSATION_VERSION, "ok": bool(value),
              "served_model": getattr(response, "model", None),
              "system_fingerprint": getattr(response, "system_fingerprint", None)})
    if value:  # an unreadable reply is retried next time, not replayed
        cache.put(fingerprint, value)
    return value or None, False


def standalone_question(app: Any, document_name: str, history: Sequence[tuple[str, str]], message: str) -> str:
    """The message as a standalone question; unchanged without history, offline, or when the rewrite is unusable."""
    if not history or not app.live:
        return message
    user = (f"Document: {document_name}\n\nConversation so far (earlier replies are not evidence):\n"
            f"{_history_text(history)}\n\nLatest message: {message}")
    app._question = message
    try:
        question, _ = call(app, _request(REWRITE_PROMPT, user, "standalone_question", "question", REWRITE_MAX_TOKENS),
                           "question", kind="rewrite")
    except ValueError:
        raise  # the budget is spent: the question cannot be answered either
    except Exception:  # noqa: BLE001 - the reader can still answer the message as typed
        return message
    if not question or len(question) > 2_000:
        return message
    return question


def reply(app: Any, *, document_name: str, history: Sequence[tuple[str, str]], message: str, question: str,
          answer: Any, cited: Sequence[int], evidence: Sequence[tuple[int, str, bool]],
          calculation: dict[str, Any] | None, page_texts: dict[int, str]) -> dict[str, Any]:
    """The natural reply to a verified answer: {"text": Markdown or None, "problems": [...], "cached": bool}.

    ``evidence`` is (page, quote, found on the page). ``text`` is None when the reply fails the checks.
    """
    pages = [page for page in dict.fromkeys(cited) if page in page_texts][:MAX_PAGES]
    parts = [f"Document: {document_name}"]
    if history:
        parts.append(f"Conversation so far (context only, not evidence):\n{_history_text(history)}")
    parts.append(f"User's latest message: {message}")
    if question != message:
        parts.append(f"Standalone question given to the reader: {question}")
    parts.append(f"Verified answer: {json.dumps(answer, ensure_ascii=False)}")
    parts.append("Cited pages: " + ", ".join(f"p. {page}" for page in pages))
    parts.append("Quotes:\n" + "\n".join(
        f'- [p. {page}] "{quote}" ({"found on the page" if found else "NOT found in the page text"})'
        for page, quote, found in evidence) if evidence else "Quotes: none")
    if calculation:
        operands = "; ".join(f"{o.get('label')} = {o.get('value')} {o.get('unit') or ''} {o.get('scale') or ''} "
                             f"({o.get('period') or 'period not stated'}, p. {o.get('page')})"
                             for o in calculation.get("operands", []))
        parts.append(f"Calculation (done by a deterministic calculator, not the model): {calculation.get('formula')} "
                     f"= {calculation.get('result')} {calculation.get('unit') or ''}; operands: {operands}")
    parts.append("Text of the cited pages (extracted, may differ slightly from the images):\n" + "\n\n".join(
        f"[p. {page}]\n{page_texts[page][:PAGE_TEXT_CHARS]}" for page in pages))
    text, cached = call(app, _request(REPLY_PROMPT, "\n\n".join(parts), "reply", "reply", REPLY_MAX_TOKENS),
                        "reply", kind="reply")
    if not text:
        return {"text": None, "problems": ["the reply was empty or unreadable"], "cached": cached}
    # a quote not found on its page is not evidence for the reply's figures
    sources = [json.dumps(answer, ensure_ascii=False), message, question,
               *(quote for _, quote, found in evidence if found),
               *(page_texts[page][:PAGE_TEXT_CHARS] for page in pages)]
    if calculation:
        sources += [str(calculation.get("result")), str(calculation.get("formula") or ""),
                    *(str(o.get("value")) for o in calculation.get("operands", []))]
    problems = check_reply(text, answer=answer, allowed_pages=pages, sources=sources,
                           asked=[message, question, json.dumps(calculation or {}, ensure_ascii=False)])
    return {"text": None if problems else text, "problems": problems, "cached": cached}


# --- checks --------------------------------------------------------------------------------------------

NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
PAGE_CITATION = re.compile(r"\[(pp?\.\s*\d+(?:\s*(?:,|and|–|-)\s*\d+)*)\]", re.IGNORECASE)
SCALE = re.compile(r"\b(thousand|million|billion|trillion)s?\b", re.IGNORECASE)
LINK = re.compile(r"https?://|www\.", re.IGNORECASE)


def numbers(text: str) -> set[Decimal]:
    out = set()
    for token in NUMBER.findall(text):
        try:
            out.add(Decimal(token.replace(",", "")).normalize())
        except InvalidOperation:
            continue
    return out


def _supported(value: Decimal, sources: set[Decimal]) -> bool:
    if value in sources:
        return True
    places = -value.as_tuple().exponent
    # shortcut: a decimal may round a calculated or quoted figure (9.52 for 9.5238); whole numbers must match.
    if not isinstance(places, int) or places <= 0:
        return False
    for source in sources:
        try:
            if source.quantize(Decimal(1).scaleb(-places)) == value:
                return True
        except InvalidOperation:  # a digit run too long to round
            continue
    return False


YEAR = re.compile(r"(?<![\d.,$])(?:19|20)\d{2}(?!\d|[.,]\d)")
PERIOD_LABEL = re.compile(r"\b(?:Q[1-4]|H[12]|FY\s?'?\d{2,4})\b", re.IGNORECASE)
_FIGURE = r"\d[\d,]*(?:\.\d+)?"
# A figure written negative: a leading minus sign, or accounting parentheses, e.g. -3.2%, −$12, ($4.5).
NEGATIVE = re.compile(rf"(?<![\w.,])[-−]\$?({_FIGURE})|\(\s?[-−]?\$?\s?({_FIGURE})\s?%?\s?\)")  # not a spaced range dash
DOWN = re.compile(r"\b(?:decreas\w*|declin\w*|fell|fall\w*|drop\w*|lower|down|negative|reduc\w*|shr[aiu]nk\w*)\b", re.I)
UP = re.compile(r"\b(?:increas\w*|grew|grow\w*|rose|rise[sn]?|rising|higher|up|gain\w*|improv\w*)\b", re.I)
# shortcut: a fixed list of headline financial measures, enough to catch a swapped metric in the demo's filings;
# synonyms (revenue vs net sales) are refused rather than equated. Upgrade with a reviewed glossary per filing.
METRIC = re.compile(r"\b(?:adjusted\s+)?(?:diluted\s+)?(?:net\s+sales|gross\s+sales|gross\s+billings|revenues?|"
                    r"gross\s+(?:profit|margin)|operating\s+(?:income|loss|margin|cash\s+flows?)|"
                    r"net\s+(?:income|loss|earnings)|earnings\s+per\s+share|eps|ebitda|free\s+cash\s+flows?|"
                    r"cash\s+flows?\s+from\s+operat\w+|cost\s+of\s+sales)\b", re.IGNORECASE)
SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")
NEGATION = re.compile(r"\b(?:not|no|never|neither|nor)\b|n't\b", re.IGNORECASE)


def _metrics(text: str) -> set[str]:
    # "Adjusted gross margin" and "gross margin" stay different measures; plural, "diluted" and spacing do not.
    terms = (re.sub(r"\s+", " ", term.lower()).replace("diluted ", "") for term in METRIC.findall(text))
    return {re.sub(r"\b(revenue|flow)s\b", r"\1", term).replace("earnings per share", "eps") for term in terms}


def _direction(text: str) -> str | None:
    down, up = bool(DOWN.search(text)), bool(UP.search(text))
    return "down" if down and not up else "up" if up and not down else None


def _negatives(text: str) -> set[Decimal]:
    return numbers(" ".join(a or b for a, b in NEGATIVE.findall(text)))


def _years_by_figure(text: str, figures: set[Decimal]) -> dict[Decimal, set[int]]:
    """For each figure written in ``text``, the nearest year in its clause, else in its sentence."""
    # shortcut: proximity, not syntax; "compared with 2023, sales rose to X" pairs X with 2023 and is refused.
    out: dict[Decimal, set[int]] = {}
    for sentence in SENTENCE.split(text):
        years = [(m.start(), int(m.group())) for m in YEAR.finditer(sentence)]
        clauses = [(m.start(), m.end()) for m in re.finditer(r"[^,]+", sentence)]
        for match in NUMBER.finditer(sentence) if years else ():
            start, end = next(c for c in clauses if c[0] <= match.start() < c[1])
            near = [year for year in years if start <= year[0] < end] or years
            nearest = min(near, key=lambda year: abs(year[0] - match.start()))[1]
            for value in numbers(match.group()):
                for figure in figures:
                    if _supported(value, {figure}):
                        out.setdefault(figure, set()).add(nearest)
    return out


def _key_figures(answer_text: str) -> set[Decimal]:
    """The figures that are the answer: its numbers without years and period labels (Q4, FY24), else all of them."""
    return numbers(PERIOD_LABEL.sub(" ", YEAR.sub(" ", answer_text))) or numbers(answer_text)


def check_reply(text: str, *, answer: Any, allowed_pages: Sequence[int], sources: Sequence[str],
                asked: Sequence[str] = ()) -> list[str]:
    """Why a reply cannot be shown (empty list: it can).

    Refused: no citation or a page not cited by the reader, figures or scale words absent from the evidence, a link,
    a verified figure left out, and, in the sentences that state it, a negation, a changed sign or direction, another
    year than the answer gives it (or, when it gives none, than the question names), or a financial measure that
    neither the verified answer nor the question (``asked``: the message, standalone question, calculation) names.
    These are rules, not understanding. Unchecked: the segment or region, the basis (as reported or constant
    currency), quarter versus year, a direction the verified answer does not state, and two figures swapped within
    one clause. The check compares the reply with the reader's verified answer: it cannot tell whether that answer
    is right.
    """
    problems = []
    if len(text) > MAX_REPLY_CHARS:
        problems.append("the reply is too long")
    cited = {int(page) for match in PAGE_CITATION.finditer(text) for page in re.findall(r"\d+", match.group(1))}
    if cited - set(allowed_pages):
        problems.append(f"it cites pages that support no part of the answer: {sorted(cited - set(allowed_pages))}")
    if allowed_pages and not cited and answer != NOT_ANSWERABLE:
        problems.append("it cites no page")
    body = PAGE_CITATION.sub(" ", text)
    known = set().union(*(numbers(source) for source in sources)) if sources else set()
    shown = numbers(body)
    unsupported = sorted(value for value in shown if not _supported(value, known))
    if unsupported:
        problems.append("figures not in the evidence: " + ", ".join(format(v, "f") for v in unsupported[:5]))
    scales = {word.lower() for source in sources for word in SCALE.findall(source)}
    new_scales = sorted({word.lower() for word in SCALE.findall(body)} - scales)
    if new_scales:
        problems.append("scale words not in the evidence: " + ", ".join(new_scales))
    if LINK.search(text):
        problems.append("it contains a link")
    answer_text = json.dumps(answer, ensure_ascii=False)
    expected = _key_figures(answer_text)
    if not expected or answer == NOT_ANSWERABLE:
        return problems
    # Every figure of the verified answer must appear (rounded decimals allowed); a year alone does not count.
    missing = sorted(value for value in expected if not any(_supported(figure, {value}) for figure in shown))
    if missing:
        problems.append("the verified figure is missing: " + ", ".join(format(v, "f") for v in missing[:5]))
        return problems
    # The sentences that state the verified figure: they must keep its sign, period and measure.
    stating = " ".join(s for s in SENTENCE.split(body)
                       if any(_supported(figure, {value}) for figure in numbers(s) for value in expected))
    answer_negative, reply_negative = bool(_negatives(answer_text) & expected), bool(_negatives(stating) & expected)
    answer_direction, reply_direction = _direction(answer_text), _direction(stating)
    if answer_negative and not reply_negative and reply_direction != "down":
        problems.append("the verified figure is negative but the reply drops the sign")
    elif reply_negative and not answer_negative and answer_direction != "down":
        problems.append("the reply makes the verified figure negative")
    elif answer_direction and reply_direction and answer_direction != reply_direction:
        problems.append(f"the reply reverses the direction of the change ({answer_direction} in the verified answer)")
    if NEGATION.search(stating) and not NEGATION.search(answer_text):
        problems.append("it negates the verified answer")
    context = " ".join([answer_text, *asked])
    # Each verified figure keeps the year the answer gives it, else a year the question or answer names.
    answer_years, named = _years_by_figure(answer_text, expected), {int(y) for y in YEAR.findall(context)}
    wrong = sorted(f"{format(figure, 'f')} to {year}" for figure, years in _years_by_figure(body, expected).items()
                   for year in years - (answer_years.get(figure) or named))
    if wrong:
        problems.append("it attaches a verified figure to another year: " + ", ".join(wrong[:5]))
    allowed_metrics = _metrics(context)
    if allowed_metrics and _metrics(stating) - allowed_metrics:
        problems.append("it names a different financial measure: " + ", ".join(sorted(_metrics(stating) - allowed_metrics)))
    return problems


# --- rehearsal without the browser -------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Run one conversation through the UI's own code path and print each turn: a rehearsal before a demo.

        python -m visualdoc.conversation FILE.pdf "First question" "Follow-up" "deep: A calculation" [--live]

    A question starting with "deep:" uses Deep analysis (the agent). Live replies are cached in the data dir, so the
    browser replays them afterwards ("cached reply, no charge"). Keyword search only (no visual encoder is loaded).
    """
    import argparse
    import logging
    import os

    from .app import B1App

    logging.disable(logging.WARNING)  # Streamlit's "no runtime" warnings on import: the UI code runs headless here
    from .streamlit_app import history_of, run_question, view_of
    logging.disable(logging.NOTSET)

    parser = argparse.ArgumentParser(prog="python -m visualdoc.conversation", description=main.__doc__.split("\n")[0])
    parser.add_argument("pdf")
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--live", action="store_true", help="paid calls (needs OPENAI_API_KEY)")
    parser.add_argument("--data-dir", default=os.environ.get("VISUALDOC_DEMO_DATA_DIR", "data/cache/demo"))
    parser.add_argument("--ceiling", type=float, default=0.10, help="session spend ceiling in USD (default 0.10)")
    args = parser.parse_args(argv)
    app = B1App(data_dir=args.data_dir, live=args.live, session_ceiling_usd=args.ceiling)
    document = app.open_document(args.pdf)
    thread: list[dict[str, Any]] = []
    for line in args.questions:
        deep = line.lower().startswith("deep:")
        question = line[5:].strip() if deep else line
        turn = run_question(app, document, question, "agent" if deep else "b1", history=history_of(thread), chat=True)
        thread.append(turn)
        print(f"\n## {'Deep analysis' if deep else 'Quick answer'}: {question}")
        if turn["standalone"] != question:
            print(f"   searched as: {turn['standalone']}")
        if turn["answer"] is None:
            print(f"   ERROR: {turn['error']}")
            continue
        v = view_of(turn["answer"])
        print(f"   state: {v['state']} · verified answer: {v['text']!r} · cited {v['cited']} · read {v['pages_read']}")
        for page, quote, score in v["evidence"]:
            found = score is not None and score >= v["threshold"]
            print(f"   p. {page} {'found' if found else 'NOT FOUND'}: {quote[:160]!r}")
        if v["calculation"]:
            print(f"   calculation: {v['calculation'].get('formula')} = {v['calculation'].get('result')}")
        reply = turn.get("reply") or {}
        if reply.get("text"):
            print("   reply: " + reply["text"].replace("\n", "\n          "))
        elif reply.get("problems"):
            print(f"   reply withheld: {'; '.join(reply['problems'])}")
        print(f"   {turn['elapsed']:.1f} s · charged ≤ ${turn['charged']:.4f} · session ${app.spent_usd:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
