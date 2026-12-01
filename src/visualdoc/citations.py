"""Check the pages a reply cites against the pages it was given.

Definitions follow notebook 03:

- a citation is *invalid* when it names a page that was not supplied;
- *off by one* when every invalid page equals a supplied page minus one, the
  signature of citing the page number printed on the page instead of the
  ``[Page N]`` tag (7 of 9 invalid image replies in the frozen E0 runs);
- a reply *cites evidence* when at least one cited page is an annotated
  evidence page (only when the evidence is known, e.g. in evaluation);
- an answer other than "Not answerable" with no citation is *missing* one.

"All cited pages were supplied" is vacuously true for an empty citation list,
so read it together with ``missing``. ``ok`` combines both.

``ok`` checks the form of a citation, not its support: it does not verify that
a cited page contains the answer (in the frozen text condition A, citation
validity was 1.000 while 7 of 40 answers were correct). ``cites_evidence`` is a
support check only against annotated evidence, so it exists only in evaluation.
"""

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from functools import lru_cache

from .answering import EvidenceQuote, NOT_ANSWERABLE


@dataclass(frozen=True)
class CitationCheck:
    cited: tuple[int, ...]
    supplied: tuple[int, ...]
    invalid: tuple[int, ...]
    off_by_one: bool
    missing: bool
    cites_evidence: bool | None

    @property
    def all_supplied(self) -> bool:
        return not self.invalid

    @property
    def ok(self) -> bool:
        return self.all_supplied and not self.missing


def check_citations(answer, cited: Iterable[int], supplied: Iterable[int], evidence: Iterable[int] | None = None) -> CitationCheck:
    cited = tuple(dict.fromkeys(cited))  # drop repeats, keep order
    supplied = tuple(supplied)
    if not supplied:
        raise ValueError("no supplied pages to check against")
    supplied_set = set(supplied)
    invalid = tuple(page for page in cited if page not in supplied_set)
    off_by_one = bool(invalid) and all(page + 1 in supplied_set for page in invalid)
    abstained = answer == NOT_ANSWERABLE
    missing = not abstained and not cited
    cites_evidence = None if evidence is None else bool(set(cited) & set(evidence))
    return CitationCheck(cited, supplied, invalid, off_by_one, missing, cites_evidence)


NUMBER_PATTERN = re.compile(r"(?<![\w.])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")


def normalize_evidence_text(text: str) -> str:
    """Normalize Unicode and spacing while preserving words, digits and punctuation."""
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def quote_match_score(quote: str, page_text: str) -> float:
    """Best normalized local similarity of a short quote to a cited page.

    The score is the largest ``SequenceMatcher(None, quote, window, autojunk=False).ratio()``
    over runs of page words ("windows") of the quote's word count -2 .. +2; a quote found
    verbatim scores 1.0. ``best_quote_match`` computes it (v1.0.1: same value, pruned search).
    """
    return best_quote_match(quote, page_text)[0]


def best_quote_match(quote: str, page_text: str) -> tuple[float, str]:
    """``(quote_match_score, best window)`` for one quote and one page, both normalized.

    The window is the first window, in the order "window length, then start", that reaches
    the score; a verbatim quote returns the quote itself. The calculator uses the window to
    check that a value sits where its quote matches (``calculator._best_window``). Results are
    cached, so the calculator's two questions about one operand cost one search.
    """
    return _best_match(normalize_evidence_text(quote), normalize_evidence_text(page_text))


# v1.1.0, condition C1: a quote longer than this (in words) is fuzzy-matched only if it is verbatim on the page.
# The fuzzy search cost grows with the quote's length times the page's; for a long quote unrelated to the page no
# exact bound prunes it (minutes per quote in v1.0.x). The readers are asked for at most 30 words; on development
# replies 0.3 % of quotes exceeded 40 words (E8: 1/227, E10: 1/445).
QUOTE_FUZZY_MAX_WORDS = 40


def bounded_quote_match(quote: str, page_text: str, max_words: int | None = QUOTE_FUZZY_MAX_WORDS) -> tuple[float, str] | None:
    """``best_quote_match``, or None for a non-verbatim quote longer than ``max_words`` (not verified)."""
    quote_norm, page_norm = normalize_evidence_text(quote), normalize_evidence_text(page_text)
    if (max_words is not None and len(quote_norm.split()) > max_words
            and not (quote_norm and quote_norm in page_norm)):
        return None
    return _best_match(quote_norm, page_norm)


@lru_cache(maxsize=256)
def _best_match(quote_norm: str, page_norm: str) -> tuple[float, str]:
    """Exact maximum of the windows' ratios, with the search pruned by two upper bounds.

    v1.0.0 computed ``ratio()`` for every window: about 5 x (page words) character-level
    matches, each up to quadratic in the quote's length (minutes for a 250-word quote). Here
    a window's ratio 2M / (|q| + |w|) is bounded above, with M the characters in matching
    blocks, by:

    1. the multiset intersection of the characters of quote and window (difflib's own
       ``quick_ratio``): matched characters are equal characters paired one to one;
    2. the longest common subsequence: matching blocks are disjoint and in the same order
       in both strings, so together they form a common subsequence.

    Windows are visited by decreasing bound 1; a window is matched exactly only if both
    bounds reach the best ratio found so far, and the search stops when bound 1 falls below
    it. A skipped window therefore has a ratio strictly below the maximum, so the maximum
    and the first window reaching it (ties broken by the original order) are unchanged.
    """
    if quote_norm and quote_norm in page_norm:
        return 1.0, quote_norm
    page_words = page_norm.split()
    target = len(quote_norm.split())
    windows = [(start, min(start + length, len(page_words)))
               for length in range(max(1, target - 2), target + 3)
               for start in range(max(1, len(page_words) - length + 1))]
    if not quote_norm or not page_norm:  # degenerate inputs keep v1.0.0's (cheap) full scan
        best, best_ratio = "", -1.0
        for start, end in windows:
            window = " ".join(page_words[start:end])
            ratio = SequenceMatcher(None, quote_norm, window, autojunk=False).ratio()
            if ratio > best_ratio:
                best, best_ratio = window, ratio
        return 0.0, best
    bounds = _multiset_bounds(quote_norm, page_words, windows)
    order = sorted(range(len(windows)), key=lambda k: (-bounds[k], k))
    masks: dict[str, int] = {}
    best_k, best_ratio = -1, -1.0
    for k in order:
        if bounds[k] < best_ratio:
            break
        start, end = windows[k]
        window = " ".join(page_words[start:end])
        total = len(quote_norm) + len(window)
        if 2.0 * _lcs_length(quote_norm, window, masks) / total < best_ratio:
            continue
        ratio = SequenceMatcher(None, quote_norm, window, autojunk=False).ratio()
        if ratio > best_ratio or (ratio == best_ratio and k < best_k):
            best_k, best_ratio = k, ratio
    start, end = windows[best_k]
    return best_ratio, " ".join(page_words[start:end])


def _multiset_bounds(quote: str, page_words: list[str], windows: list[tuple[int, int]]) -> list[float]:
    """2 |chars(quote) ∩ chars(window)| / (|quote| + |window|) for every window, by sliding counts.

    Equal to ``SequenceMatcher(None, quote, window).quick_ratio()``: an upper bound on ``ratio()``.
    """
    need = Counter(quote)
    space_need = need.get(" ", 0)
    out = [0.0] * len(windows)
    k = 0
    while k < len(windows):
        # Windows come in runs of one length with consecutive starts: slide within each run.
        start, end = windows[k]
        size = end - start
        run_end = k
        while (run_end + 1 < len(windows) and windows[run_end + 1][1] - windows[run_end + 1][0] == size
               and windows[run_end + 1][0] == windows[run_end][0] + 1):
            run_end += 1
        have: Counter = Counter()
        common = 0
        chars = 0

        def add(word: str, sign: int) -> None:
            nonlocal common, chars
            for ch in word:
                if ch in need:
                    if sign > 0:
                        if have[ch] < need[ch]:
                            common += 1
                        have[ch] += 1
                    else:
                        have[ch] -= 1
                        if have[ch] < need[ch]:
                            common -= 1
            chars += sign * len(word)

        for word in page_words[start:end]:
            add(word, 1)
        spaces = max(0, size - 1)  # constant within a run
        space_common = min(space_need, spaces)
        for j in range(k, run_end + 1):
            if j > k:
                add(page_words[windows[j][0] - 1], -1)
                add(page_words[windows[j][1] - 1], 1)
            length = chars + spaces
            out[j] = 2.0 * (common + space_common) / (len(quote) + length)
        k = run_end + 1
    return out


def _lcs_length(a: str, b: str, masks: dict) -> int:
    """Length of the longest common subsequence of a and b (bit-parallel, Hyyrö 2004).

    One machine-word-parallel step per character of ``a`` over a bit vector as long as ``b``;
    ``masks`` is scratch space for b's character positions.
    """
    masks.clear()
    for position, ch in enumerate(b):
        masks[ch] = masks.get(ch, 0) | (1 << position)
    full = (1 << len(b)) - 1
    v = full
    for ch in a:
        u = v & masks.get(ch, 0)
        v = ((v + u) | (v - u)) & full
    return len(b) - v.bit_count()


def _canonical_numbers(value) -> tuple[str, ...]:
    if isinstance(value, bool):
        return ()
    if isinstance(value, (int, float, Decimal)):
        raw = [str(value)]
    elif isinstance(value, list):
        return tuple(dict.fromkeys(number for item in value for number in _canonical_numbers(item)))
    else:
        raw = NUMBER_PATTERN.findall(str(value))
    canonical = []
    for number in raw:
        percent = str(number).endswith("%")
        cleaned = str(number).removesuffix("%").replace(",", "")
        try:
            normalized = format(Decimal(cleaned).normalize(), "f")
        except InvalidOperation:
            continue
        canonical.append(normalized + ("%" if percent else ""))
    return tuple(dict.fromkeys(canonical))


@dataclass(frozen=True)
class GroundingCheck:
    quote_scores: tuple[tuple[int, float], ...]
    invalid_evidence_pages: tuple[int, ...]
    missing_evidence_pages: tuple[int, ...]
    numeric_support: bool | None
    answer_numbers: tuple[str, ...]
    derived_numbers: bool
    answer_requires_evidence: bool
    threshold: float
    long_quotes: tuple[int, ...] = ()  # v1.1.0: pages whose quote was too long to verify (not verbatim, > 40 words)

    @property
    def quotes_supported(self) -> bool:
        return (
            not self.invalid_evidence_pages
            and not self.missing_evidence_pages
            and (not self.answer_requires_evidence or bool(self.quote_scores))
            and all(score >= self.threshold for _, score in self.quote_scores)
        )

    @property
    def ok(self) -> bool:
        return self.quotes_supported and self.numeric_support is not False


def check_grounding(
    answer,
    cited: Iterable[int],
    evidence: Iterable[EvidenceQuote],
    page_texts: Mapping[int, str],
    *,
    threshold: float = 0.9,
    derived_numbers: bool = False,
) -> GroundingCheck:
    """Verify B1 evidence passages and numeric answers against cited-page text.

    A calculation may set ``derived_numbers=True``: the source numbers must then
    be checked by a later derivation validator, so this form check does not
    incorrectly require the computed result to appear verbatim.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("quote threshold must be between 0 and 1")
    cited = tuple(dict.fromkeys(cited))
    evidence = tuple(evidence)
    cited_set = set(cited)
    invalid = tuple(item.page for item in evidence if item.page not in cited_set or item.page not in page_texts)
    represented = {item.page for item in evidence if item.page in cited_set}
    missing = () if answer == NOT_ANSWERABLE else tuple(page for page in cited if page not in represented)
    matches = [bounded_quote_match(item.quote, page_texts.get(item.page, "")) for item in evidence]
    scores = tuple((item.page, 0.0 if match is None else match[0]) for item, match in zip(evidence, matches))
    long_quotes = tuple(item.page for item, match in zip(evidence, matches) if match is None)

    answer_numbers = _canonical_numbers(answer)
    if answer == NOT_ANSWERABLE or not answer_numbers or derived_numbers:
        numeric_support = None
    else:
        cited_numbers = set(_canonical_numbers(" ".join(page_texts.get(page, "") for page in cited)))
        numeric_support = all(number in cited_numbers for number in answer_numbers)
    return GroundingCheck(
        scores, invalid, missing, numeric_support, answer_numbers, derived_numbers,
        answer != NOT_ANSWERABLE, threshold, long_quotes,
    )


# --- period column check (v1.2.0, condition C4: a warning only; no answer is changed) -----------------------------
#
# Multi-year financial tables print one column per period. On independent filings (acceptance_v1) about half the
# wrong answers were the right row in the previous year's column. This check finds, for a single-year question, the
# column a numeric answer is printed in, from the year header above its row, and reports a mismatch. Strict by design
# (otherwise undecided): the header holds only distinct years (a range is one column), the row exactly one number per
# year column, the value 3+ significant digits and on exactly one line of the page; dated headers (fiscal year ends)
# are not interpreted. Rules frozen on TAT-DQA dev (258 single-year questions: 1 false alarm on gold answers; 79/85
# simulated other-column answers flagged) before any out-of-sample check.

YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
MONTHS = re.compile(r"\b(jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|june?|july?|aug(ust)?|sep(tember)?|oct(ober)?|nov(ember)?|dec(ember)?)\b", re.I)
NUM = re.compile(r"\(?-?\$?\s?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\)?%?")


def _value(token: str):
    raw = token.strip().replace("$", "").replace(",", "").replace("%", "").strip()
    negative = raw.startswith("(") and raw.endswith(")") or raw.startswith("-")
    raw = raw.strip("()-").strip()
    try:
        value = Decimal(raw)
    except InvalidOperation:
        return None
    return -value if negative else value


def question_year(question: str):
    years = set(YEAR.findall(question))
    if len(years) != 1:
        return None  # no year, or a comparison of years: no single column is asked for
    if re.search(r"\b(change|increase|decrease|growth|difference|average|compared?|from)\b", question, re.I):
        return None
    return years.pop()


def answer_value(answer):
    if isinstance(answer, bool):
        return None
    tokens = NUM.findall(str(answer))
    if len(tokens) != 1:
        return None
    return _value(tokens[0])


YEAR_COLUMN = re.compile(r"(?<!\d)(?:19|20)\d{2}(?:\s*[-–]\s*(?:19|20)?\d{2})?(?!\d)")


def header_years(line: str):
    """The year columns of a header line: only distinct years (a range is one column), no other number."""
    columns = YEAR_COLUMN.findall(line)
    if len(columns) < 2 or len(set(columns)) != len(columns) or MONTHS.search(line):
        return None
    rest = YEAR_COLUMN.sub(" ", line)
    if NUM.search(rest):
        return None
    return [c if YEAR.fullmatch(c) else None for c in columns]  # a range column has no single year


def column_year(page_text: str, value: Decimal):
    """(year of the column holding value, header years) when a year header sits above a row holding value; else None.

    Strict: the row must hold exactly one number per year column, and the header only years. Otherwise undecided.
    """
    lines = page_text.splitlines()
    if len(abs(value).normalize().as_tuple().digits) < 3:
        return None  # short numbers (2.7, 0.6) recur by coincidence across a page's tables
    rows = []
    for i, line in enumerate(lines):
        values = [_value(t) for t in NUM.findall(line) if not YEAR.fullmatch(t.strip())]
        hits = [j for j, v in enumerate(values) if v is not None and abs(v) == abs(value)]
        if hits:
            rows.append((i, values, hits))
    if len(rows) != 1:
        return None  # the value is printed on several lines (or none): which one was read is unknown
    for i, values, hits in rows:
        if len(hits) != 1 or len(values) < 2:
            return None
        for k in range(i - 1, max(-1, i - 40), -1):
            years = header_years(lines[k])
            if years is None:
                continue
            if len(values) != len(years) or years[hits[0]] is None:
                return None
            return years[hits[0]], [y for y in years if y]
        return None
    return None


NON_CALENDAR_FISCAL_YEAR = re.compile(
    r"fiscal (?:year|years|quarter)s? (?:end(?:ed|ing|s)?|close[sd]?)\b[^.]{0,80}?\b(?:january|february|march|april|may|june|"
    r"july|august|september|october|november)\b|\b5[23][- ]week\b|fiscal (?:years? )?\d{4} (?:ended|ending)", re.I)


def non_calendar_fiscal_year(document_texts) -> bool:
    """True when a filing states a fiscal year that does not end in December (or a 52/53-week year).

    Its column headers then carry period-end years (fiscal 2024 = the column dated 2025), which the year-header rule
    cannot map: the period check stays silent for such a document. A guard can only remove warnings.
    """
    return any(NON_CALENDAR_FISCAL_YEAR.search(text or "") for text in document_texts)


def period_column_check(question: str, answer, page_texts, document_texts=None):
    """None, or (asked year, column year, page) when ``answer`` is printed in another year's column of a page."""
    year = question_year(question)
    value = answer_value(answer)
    if year is None or value is None:
        return None
    if document_texts is not None and non_calendar_fiscal_year(document_texts):
        return None
    for page, text in page_texts.items():
        found = column_year(text, value)
        if found is not None:
            column, years = found
            if year in years and column != year:
                return year, column, page
            return None
    return None
