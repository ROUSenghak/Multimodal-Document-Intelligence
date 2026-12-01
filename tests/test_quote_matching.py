"""v1.0.1 quote matcher: the pruned search must return exactly v1.0.0's scores and windows, faster.

The oracle below is v1.0.0's code (``citations.quote_match_score`` and ``calculator._best_window`` at the
tag v1.0.0), copied unchanged. Scores are compared with ``==`` (bit-identical floats), windows as strings.
"""
import random
import time
from difflib import SequenceMatcher

import pytest

from visualdoc import calculator, citations
from visualdoc.citations import _lcs_length, best_quote_match, check_grounding, normalize_evidence_text, quote_match_score
from visualdoc.answering import EvidenceQuote
from visualdoc.documents import extract_pages


def oracle_score(quote, page_text):  # v1.0.0 citations.quote_match_score
    quote_norm, page_norm = normalize_evidence_text(quote), normalize_evidence_text(page_text)
    if not quote_norm or not page_norm:
        return 0.0
    if quote_norm in page_norm:
        return 1.0
    quote_words, page_words = quote_norm.split(), page_norm.split()
    target = len(quote_words)
    if target == 0:
        return 0.0
    lengths = range(max(1, target - 2), target + 3)
    return max(
        (
            SequenceMatcher(None, quote_norm, " ".join(page_words[start:start + length]), autojunk=False).ratio()
            for length in lengths
            for start in range(max(1, len(page_words) - length + 1))
        ),
        default=0.0,
    )


def oracle_window(quote, page_text):  # v1.0.0 calculator._best_window
    quote_norm, page_norm = normalize_evidence_text(quote), normalize_evidence_text(page_text)
    if quote_norm and quote_norm in page_norm:
        return quote_norm
    quote_words, page_words = quote_norm.split(), page_norm.split()
    target = len(quote_words)
    best, best_ratio = "", -1.0
    for length in range(max(1, target - 2), target + 3):
        for start in range(max(1, len(page_words) - length + 1)):
            window = " ".join(page_words[start:start + length])
            ratio = SequenceMatcher(None, quote_norm, window, autojunk=False).ratio()
            if ratio > best_ratio:
                best, best_ratio = window, ratio
    return best


def assert_same(quote, page):
    score, window = best_quote_match(quote, page)
    assert score == oracle_score(quote, page), (quote, page)
    assert quote_match_score(quote, page) == score
    assert window == oracle_window(quote, page) == calculator._best_window(quote, page), (quote, page)


def lcs_dp(a, b):
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(b):
            current.append(previous[j] + 1 if x == y else max(previous[j + 1], current[j]))
        previous = current
    return previous[-1]


def test_bit_parallel_lcs_equals_dynamic_programming():
    rng = random.Random(7)
    for _ in range(2000):
        a = "".join(rng.choice("ab c.") for _ in range(rng.randint(0, 40)))
        b = "".join(rng.choice("abc .") for _ in range(rng.randint(0, 70)))
        assert _lcs_length(a, b, {}) == lcs_dp(a, b)


def test_both_bounds_never_undercut_the_ratio():
    """The pruning is exact only if each bound is >= SequenceMatcher.ratio() for every window."""
    rng = random.Random(11)
    for _ in range(1500):
        a = " ".join(rng.choice(["ab", "ba", "a", "b", "abb", "x"]) for _ in range(rng.randint(1, 8)))
        b = " ".join(rng.choice(["ab", "ba", "a", "b", "bab", "y"]) for _ in range(rng.randint(1, 9)))
        ratio = SequenceMatcher(None, a, b, autojunk=False).ratio()
        assert 2.0 * _lcs_length(a, b, {}) / (len(a) + len(b)) >= ratio
        assert citations._multiset_bounds(a, b.split(), [(0, len(b.split()))])[0] >= ratio
        assert citations._multiset_bounds(a, b.split(), [(0, len(b.split()))])[0] == \
            SequenceMatcher(None, a, b, autojunk=False).quick_ratio()


def test_random_small_alphabet_inputs_with_many_ties():
    """Few distinct words make many windows score the same: the first window in v1.0.0's order must win."""
    rng = random.Random(20261201)
    vocabulary = ["ab", "ba", "a", "b", "aab", "abb", "c", "ca", "1,234", "(56)", "."]
    for _ in range(600):
        page = " ".join(rng.choice(vocabulary) for _ in range(rng.randint(1, 40)))
        quote = " ".join(rng.choice(vocabulary) for _ in range(rng.randint(1, 9)))
        if rng.random() < 0.3:  # a near-verbatim quote: a page run with one character changed
            words = page.split()
            start = rng.randrange(len(words))
            run = " ".join(words[start:start + rng.randint(1, 8)])
            i = rng.randrange(len(run))
            quote = run[:i] + rng.choice("abcx") + run[i + 1:]
        assert_same(quote, page)


@pytest.mark.parametrize(("quote", "page"), [
    ("", ""), ("", "some page text"), ("quote", ""), ("   ", "a b"), ("a", "a"), ("a b c d e f g", "a"),
    ("one two three", "one two three"), ("one two thrxe", "one two three four"),
    ("Net sales 177,866", "Net sales\n177,866 135,987"), ("ÉTÉ  ﬁnal", "été final report"),
])
def test_degenerate_and_unicode_inputs(quote, page):
    assert_same(quote, page)


_PAGES = {}


@pytest.fixture
def amazon_pages(mmlb_pdf):
    if not _PAGES:  # extracted once per session
        _PAGES.update({page.page: page.text for page in extract_pages(mmlb_pdf("AMAZON_2017_10K.pdf"))})
    return _PAGES


def typo(text):
    i = next(i for i, ch in enumerate(text) if ch.isalpha() and i > len(text) // 3)
    return text[:i] + ("x" if text[i] != "x" else "y") + text[i + 1:]


def test_development_page_text_cases(amazon_pages):
    """Real 10-K pages (development document): verbatim, near-verbatim, other-page and dot-leader quotes."""
    pages = sorted(amazon_pages, key=lambda p: len(amazon_pages[p].split()))
    rng = random.Random(3)
    for page in [pages[10], pages[len(pages) // 3], pages[len(pages) // 2]]:
        words = amazon_pages[page].split()
        other = amazon_pages[pages[(pages.index(page) + 5) % len(pages)]].split()
        for n in (1, 3, 8, 15):
            start = rng.randrange(max(1, len(words) - n))
            run = " ".join(words[start:start + n])
            assert_same(run, amazon_pages[page])
            assert_same(typo(run) if any(c.isalpha() for c in run[len(run) // 3:]) else run + "x", amazon_pages[page])
            assert_same(" ".join(other[:n]), amazon_pages[page])
        assert_same("Item 7. " + " ".join(["."] * 12), amazon_pages[page])


def test_grounding_check_is_unchanged(amazon_pages):
    page = sorted(amazon_pages, key=lambda p: len(amazon_pages[p].split()))[30]
    words = amazon_pages[page].split()
    evidence = [EvidenceQuote(page, " ".join(words[5:15])), EvidenceQuote(page, typo(" ".join(words[20:32])))]
    result = check_grounding("x", [page], evidence, amazon_pages)
    assert result.quote_scores == tuple((page, oracle_score(item.quote, amazon_pages[page])) for item in evidence)


def dotted_table_page(rows=40):
    """A financial table page with spaced dot leaders, as PyMuPDF extracts them ("Net sales . . . . $ 1,234")."""
    rng = random.Random(5)
    labels = ["Net sales", "Cost of sales", "Gross profit", "Operating expenses", "Research and development",
              "Selling, general and administrative", "Operating income", "Interest expense", "Other income, net",
              "Income before taxes", "Provision for income taxes", "Net income"]
    lines = []
    for i in range(rows):
        dots = " ".join(["."] * rng.randint(8, 30))
        lines.append(f"{labels[i % len(labels)]} {dots} $ {rng.randint(100, 99_999):,} $ {rng.randint(100, 99_999):,}")
    return "\n".join(lines)


def test_a_copied_dot_leader_table_span_is_fast_and_identical():
    """The reader copies table lines but miscounts the leader dots: v1.0.0 took about 68 s for a 130-word span
    of a 1,124-word development page (one score plus one window); the pruned search takes well under a second."""
    page = dotted_table_page()
    words = page.split()
    small = " ".join(w for i, w in enumerate(words[20:60]) if not (w == "." and i % 7 == 0))
    assert_same(small, page)  # the oracle is affordable at this length
    span = " ".join(w for i, w in enumerate(words[20:150]) if not (w == "." and i % 7 == 0))
    citations._best_match.cache_clear()
    started = time.perf_counter()
    score, _ = best_quote_match(span, page)
    assert time.perf_counter() - started < 3.0 and score > 0.9


def test_the_calculator_searches_each_operand_once(amazon_pages):
    page = sorted(amazon_pages)[40]
    quote = typo(" ".join(amazon_pages[page].split()[10:22]))
    citations._best_match.cache_clear()
    quote_match_score(quote, amazon_pages[page])
    calculator._best_window(quote, amazon_pages[page])
    info = citations._best_match.cache_info()
    assert (info.misses, info.hits) == (1, 1)
