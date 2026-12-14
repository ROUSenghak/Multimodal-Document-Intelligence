"""Prototype: the sentences in which a filing defines its fiscal years (deterministic, verbatim, with pages)."""
import re

MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
DATE = rf"{MONTH}\s+\d{{1,2}},?\s+(?:19|20)\d{{2}}"
# A fiscal label: fiscal 2024, fiscal year 2024, FY2024, Fiscal 2025, or a quoted year “2024”.
LABEL = r"(?:\bfiscal(?:\s+year)?\s+(?:19|20)\d{2}\b|\bFY\s?(?:19|20)?\d{2}\b|[“\"](?:fiscal\s+(?:year\s+)?)?(?:19|20)\d{2}[,]?[”\"])"
CUE = r"(?:\brefer(?:s|red)?\s+to\b|\brepresent(?:s|ed)?\b|\breferences\s+to\b|\bmeans?\b|\bdesignated\b|\bconsist(?:s|ed)?\s+of\b|\bis\s+the\b|\bare\s+the\b)"
SENTENCE = re.compile(r"[^.!?]*(?:\.\d[^.!?]*)*[.!?]")


def sentences(text: str):
    flat = " ".join(text.split())
    # split on sentence ends, but not inside numbers like 1,234.5 or abbreviations like U.S.
    return [s.strip() for s in re.split(r"(?<=[a-z0-9)”\"])\.\s+(?=[A-Z“\"(])", flat) if s.strip()]


CROSS_REFERENCE = re.compile(r"\brefer(?:s|red)?\s+to\s+(?:Item|Part|Note|our\s+(?:Annual|Quarterly)|the\s+(?:Annual|Quarterly)|"
                             r"Form|Exhibit|Section|page)\b", re.I)
PERIOD = rf"(?:\b(?:ended|ending|end)\b[^.;]{{0,40}}?{DATE})"


def is_definition(sentence: str) -> bool:
    """A sentence that links fiscal-year labels to period dates, at most 90 words, not a cross-reference:
    "<label> ... refer to / represent / are references to ... ended <date>", or "<date> (<label>)"."""
    if len(sentence.split()) > 90 or CROSS_REFERENCE.search(sentence):
        return False
    if not re.search(LABEL, sentence, re.I) or not re.search(DATE, sentence):
        return False
    parenthetical = re.search(rf"{DATE}\s*\(\s*{LABEL}", sentence, re.I)
    linked = re.search(rf"{LABEL}.{{0,200}}?{CUE}.{{0,160}}?{PERIOD}", sentence, re.I)
    return bool(parenthetical or linked)


def fiscal_key(page_texts: dict, limit: int = 2):
    """Up to ``limit`` defining sentences [(page, sentence)], the most specific first (most labels with dates)."""
    found, seen = [], set()
    for page in sorted(page_texts):
        for s in sentences(page_texts[page] or ""):
            if is_definition(s) and s not in seen:
                seen.add(s)
                found.append((page, s))
    found.sort(key=lambda item: (-len(re.findall(DATE, item[1])), item[0]))
    return found[:limit]
