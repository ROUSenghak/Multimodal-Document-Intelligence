"""Deterministic financial calculator for the agent's ``calculate`` tool.

The reader (a vision-language model) may only *propose* a calculation: it names its
operands, each with the value as printed, its unit, scale, reporting period, the page it
was read from and a verbatim quote, and either a short arithmetic expression over the
operand ids or a named metric from the registry below. This module decides whether the
calculation may run and, if so, computes it exactly. Every check runs **before** any
arithmetic; a failed check returns ``status="refused"`` with its reasons, never a number.

Checks, in order:

1. Form: 1-8 operands, unique ids (``^[a-z][a-z0-9_]{0,31}$``), known units and scales,
   exactly one of ``expression`` / ``metric``.
2. Values: parsed into ``Decimal`` from the printed form ("1,234.5", "(1,234)", "-1,234",
   "12.5%", "$1,234", unicode minus). No float is ever used for a value.
3. Provenance, per operand: the page was seen in the episode; the quote matches the page
   text (``citations.quote_match_score`` >= 0.9); the value's magnitude occurs as a number
   in the quote *and* in the page text (native layer or OCR). Without page text nothing
   can be verified, so the calculation is refused.
4. Currencies, scales, periods: one currency per calculation; percent, ratio and days are
   dimensionless and must be at scale "units". A free expression over one period runs as is; one
   that mixes periods runs only when every operand's period names its 4-digit year, and its
   result is flagged with each operand's period (deviation D1 of fin_eval_v1). Registry
   metrics declare period roles (current, prior), which are enforced.
5. Expression: parsed with ``ast`` and checked against a whitelist (``+ - * /``, unary
   ``+``/``-``, parentheses, operand ids, numeric literals); at most 200 characters, depth
   10 and 30 value nodes. Units are inferred dimensionally before any value is computed:
   ``+``/``-`` need identical units, currency / same currency is a ratio, currency / shares
   is "<currency> per share".

**No eval.** The expression is never passed to ``eval``, ``exec`` or ``compile``: the
parsed tree is walked by ``_Evaluator``, which knows only the whitelisted node types and
computes with ``Decimal`` in a local context of 34 significant digits. Division by zero,
overflow and every other arithmetic signal refuse the calculation.

A result from a free expression is flagged "formula supplied by the model: definition not
validated". A registry metric carries its definition and convention, written from standard
textbook conventions (not fitted to any benchmark), so the user can see which convention
was applied. Correct arithmetic is not a correct financial interpretation: the operands'
choice and the metric's convention remain the user's to check.
"""

import ast
import decimal
import re
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from .citations import (QUOTE_FUZZY_MAX_WORDS, _canonical_numbers, best_quote_match, bounded_quote_match,
                        normalize_evidence_text)

CURRENCIES = (
    "USD", "EUR", "GBP", "JPY", "CNY", "CAD", "CHF", "AUD", "HKD", "SEK", "NOK", "DKK",
    "INR", "KRW", "SGD", "BRL", "MXN", "ZAR",
)
UNITS = CURRENCIES + ("shares", "count", "percent", "ratio", "days")
SCALES = {"units": 1, "thousands": 10**3, "millions": 10**6, "billions": 10**9}
SCALED_UNITS = frozenset(CURRENCIES) | {"shares", "count"}  # base quantities that a report prints in thousands/millions
DIMENSIONLESS_UNITS = frozenset({"percent", "ratio"})

MAX_OPERANDS = 8
MAX_EXPRESSION_CHARS = 200
MAX_DEPTH = 10
MAX_VALUE_NODES = 30
MAX_DECIMALS = 10
DEFAULT_MAX_DECIMALS = 12
QUOTE_THRESHOLD = 0.9
PRECISION = 34

OPERAND_ID = re.compile(r"[a-z][a-z0-9_]{0,31}")
_NUMBER = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+")
_CURRENCY_SYMBOLS = "$€£¥"
MODEL_FORMULA_FLAG = "formula supplied by the model: definition not validated"
_PERIOD_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")  # a 4-digit year in a period label


# --- public data types ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Operand:
    id: str
    label: str
    value: str  # as printed on the page
    unit: str
    scale: str
    period: str
    page: int
    quote: str


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class Metric:
    id: str
    name: str
    formula: str  # an expression over role names, checked by the same whitelist
    roles: Mapping[str, Mapping[str, str]]  # role -> {"unit_kind": ..., "period": ...}
    result_unit: str  # "ratio", "percent", "days", "currency", "currency per share" or "input" (same as the operands)
    definition: str
    convention: str


@dataclass(frozen=True)
class CalcResult:
    calculation_id: str
    status: str  # "ok" or "refused"
    result: str | None  # Decimal in plain notation, in ``scale`` for scaled units
    unit: str | None
    scale: str | None  # None for dimensionless results
    mode: str  # "expression" or "metric"
    expression: str | None
    metric: str | None
    definition: str | None
    formula: str
    substituted: str
    checks: tuple[Check, ...]
    reasons: tuple[str, ...]
    flags: tuple[str, ...]
    operands: tuple[Operand, ...]
    raw_result: str | None = None  # the unrounded result when ``decimals`` was requested

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def tool_text(self) -> str:
        """The compact text the model reads as the tool result."""
        if not self.ok:
            return (f"calculation {self.calculation_id}: REFUSED, nothing was computed. Reasons: "
                    + "; ".join(self.reasons) + ".")
        unit = self.unit + (f" ({self.scale})" if self.scale and self.scale != "units" else "")
        passed = sum(check.ok for check in self.checks)
        text = (f"calculation {self.calculation_id}: ok. result = {self.result} {unit}. "
                f"formula: {self.formula} = {self.substituted}. checks passed: {passed}/{len(self.checks)}.")
        if self.definition:
            text += f" definition: {self.definition}"
        if self.flags:
            text += " flags: " + "; ".join(self.flags) + "."
        text += f" To give this as the answer, call finish with calculation_id \"{self.calculation_id}\"."
        return text


# --- metric registry -----------------------------------------------------------------------------


def _roles(**roles: tuple[str, str]) -> dict[str, dict[str, str]]:
    return {role: {"unit_kind": kind, "period": period} for role, (kind, period) in roles.items()}


_C = ("currency", "current")
METRICS: dict[str, Metric] = {metric.id: metric for metric in (
    Metric("gross_margin", "Gross margin", "gross_profit / revenue * 100",
           _roles(gross_profit=_C, revenue=_C), "percent",
           "Gross profit divided by revenue (net sales), in percent.",
           "Gross profit as reported; if only cost of sales is reported, compute revenue - cost of sales first."),
    Metric("operating_margin", "Operating margin", "operating_income / revenue * 100",
           _roles(operating_income=_C, revenue=_C), "percent",
           "Operating income divided by revenue (net sales), in percent.",
           "Operating income as reported on the income statement (GAAP), not adjusted."),
    Metric("net_margin", "Net profit margin", "net_income / revenue * 100",
           _roles(net_income=_C, revenue=_C), "percent",
           "Net income divided by revenue (net sales), in percent.",
           "Net income attributable to the company as reported."),
    Metric("current_ratio", "Current ratio", "current_assets / current_liabilities",
           _roles(current_assets=_C, current_liabilities=_C), "ratio",
           "Total current assets divided by total current liabilities.",
           "Balance-sheet totals at the same period end."),
    Metric("debt_to_equity", "Debt-to-equity ratio", "total_debt / total_equity",
           _roles(total_debt=_C, total_equity=_C), "ratio",
           "Total debt divided by total shareholders' equity.",
           "Which line items form total debt is chosen by the operands supplied (e.g. short- plus long-term "
           "borrowings); this registry does not decide it. Ending balances."),
    Metric("return_on_assets", "Return on assets", "net_income / total_assets * 100",
           _roles(net_income=_C, total_assets=_C), "percent",
           "Net income divided by total assets, in percent.",
           "Ending total assets of the same fiscal year, not the average of opening and closing balances."),
    Metric("return_on_equity", "Return on equity", "net_income / total_equity * 100",
           _roles(net_income=_C, total_equity=_C), "percent",
           "Net income divided by total shareholders' equity, in percent.",
           "Ending shareholders' equity of the same fiscal year, not the average."),
    Metric("effective_tax_rate", "Effective tax rate", "income_tax_expense / pretax_income * 100",
           _roles(income_tax_expense=_C, pretax_income=_C), "percent",
           "Provision for income taxes divided by income before income taxes, in percent.",
           "Both from the income statement of the same fiscal year."),
    Metric("asset_turnover", "Asset turnover", "revenue / total_assets",
           _roles(revenue=_C, total_assets=_C), "ratio",
           "Revenue divided by total assets.",
           "Ending total assets, not the average."),
    Metric("interest_coverage", "Interest coverage", "operating_income / interest_expense",
           _roles(operating_income=_C, interest_expense=_C), "ratio",
           "Operating income (EBIT) divided by interest expense.",
           "Interest expense as a positive amount; operating income as reported."),
    Metric("days_payable_outstanding", "Days payable outstanding", "accounts_payable / cost_of_sales * 365",
           _roles(accounts_payable=_C, cost_of_sales=_C), "days",
           "Accounts payable divided by cost of sales, times 365.",
           "Ending accounts payable, not the average; a 365-day year."),
    Metric("eps", "Earnings per share", "net_income / weighted_average_shares",
           _roles(net_income=_C, weighted_average_shares=("shares", "current")), "currency per share",
           "Net income divided by the weighted-average number of shares outstanding.",
           "Use basic or diluted shares consistently with the question; the operand label records which."),
    Metric("change", "Change between two periods", "current - prior",
           _roles(current=("any", "current"), prior=("any", "prior")), "input",
           "The current-period value minus the prior-period value.",
           "Both values in the same unit; a negative result is a decrease."),
    Metric("percent_change", "Percent change between two periods", "(current - prior) / prior * 100",
           _roles(current=("any", "current"), prior=("any", "prior")), "percent",
           "(current - prior) divided by prior, in percent.",
           "Relative to the prior-period value; undefined when the prior value is zero."),
    Metric("average", "Average of two period-end balances", "(current + prior) / 2",
           _roles(current=("any", "current"), prior=("any", "prior")), "input",
           "The mean of the current and prior period-end values.",
           "A simple two-point average of opening and closing balances."),
)}


# --- strict JSON schema of the tool's parameters ------------------------------------------------

_OPERAND_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["id", "label", "value", "unit", "scale", "period", "page", "quote"],
    "properties": {
        "id": {"type": "string", "description": "Short lowercase identifier used in the expression, e.g. total_debt."},
        "label": {"type": "string", "description": "The line item as named in the document."},
        "value": {"type": "string", "description": "The number exactly as printed, e.g. \"41,190\" or \"(1,234)\"."},
        "unit": {"type": "string", "enum": list(UNITS)},
        "scale": {"type": "string", "enum": list(SCALES), "description": "The scale stated by the table, e.g. millions."},
        "period": {"type": "string", "description": "Reporting period, e.g. FY2021 or 2021-12-31."},
        "page": {"type": "integer", "description": "1-based page the value was read from (a page you have seen)."},
        "quote": {"type": "string", "description": "Short verbatim text from that page containing the value."},
    },
}
CALCULATE_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["operands", "expression", "metric", "roles", "output_scale", "decimals"],
    "properties": {
        "operands": {"type": "array", "items": _OPERAND_SCHEMA, "description": f"1 to {MAX_OPERANDS} operands."},
        "expression": {"type": ["string", "null"],
                       "description": "Arithmetic over operand ids with + - * / and parentheses; null when metric is used."},
        "metric": {"type": ["string", "null"], "enum": [*METRICS, None],
                   "description": "A registry metric; null when expression is used."},
        "roles": {
            "type": ["array", "null"],
            "description": "For a metric: which operand fills each role. null for an expression.",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["role", "operand_id"],
                "properties": {"role": {"type": "string"}, "operand_id": {"type": "string"}},
            },
        },
        "output_scale": {"type": ["string", "null"], "enum": [*SCALES, None],
                         "description": "Scale of a monetary result; null for the operands' largest scale."},
        "decimals": {"type": ["integer", "null"], "description": f"Round the result to 0-{MAX_DECIMALS} decimals; null for exact."},
    },
}


# --- value parsing and provenance ---------------------------------------------------------------


def parse_value(text: Any) -> tuple[Decimal, bool]:
    """(signed Decimal, printed with a percent sign) from a printed number; ValueError otherwise."""
    if not isinstance(text, str):
        raise ValueError("the value must be a string as printed")
    s = text.strip().replace("−", "-")
    if not s or len(s) > 40:
        raise ValueError(f"value {text!r} is empty or too long")
    s = s.lstrip(_CURRENCY_SYMBOLS).strip()
    parenthesised = s.startswith("(") and s.endswith(")")
    if parenthesised:
        s = s[1:-1].strip()
    sign = ""
    if s[:1] in "+-":
        sign, s = s[0], s[1:].strip()
    if sign and s.startswith("(") and s.endswith(")"):
        parenthesised = True
    if parenthesised and sign:
        raise ValueError(f"value {text!r} has both parentheses and a sign")
    s = s.lstrip(_CURRENCY_SYMBOLS).strip()
    percent = s.endswith("%")
    if percent:
        s = s[:-1].strip()
    if not _NUMBER.fullmatch(s):
        raise ValueError(f"value {text!r} is not a number as printed (e.g. 1,234.5 or (1,234) or 12.5%)")
    number = Decimal(s.replace(",", ""))
    if parenthesised or sign == "-":
        number = number.copy_negate()  # exact: no context rounding, whatever the number of digits
    return number, percent


def _magnitude_forms(text: str) -> set[str]:
    """Canonical magnitudes of every number in a text (sign and percent sign removed)."""
    return {number.removesuffix("%").lstrip("+-") for number in _canonical_numbers(text)}


def _canonical_magnitude(value: Decimal) -> str:
    return format(abs(value).copy_abs().normalize(decimal.Context(prec=PRECISION)), "f")


def _printed_signs(text: str, magnitude: str) -> set[str]:
    """How the number ``magnitude`` is printed in ``text``: "negative" if in parentheses or after a minus sign,
    "positive" otherwise (both when it occurs in both forms)."""
    signs = set()
    for match in _NUMBER.finditer(text):
        try:
            found = format(Decimal(match.group(0).replace(",", "")).normalize(decimal.Context(prec=PRECISION)), "f")
        except decimal.InvalidOperation:
            continue
        if found != magnitude:
            continue
        before = text[: match.start()].rstrip().rstrip(_CURRENCY_SYMBOLS).rstrip()
        after = text[match.end():].lstrip().lstrip("%").lstrip()
        negative = before.endswith(("-", "−")) or (before.endswith("(") and after.startswith(")"))
        signs.add("negative" if negative else "positive")
    return signs


def _best_window(quote: str, page_text: str) -> str:
    """The run of page words that best matches the quote (the window ``quote_match_score`` scores).

    Checking that the operand's value lies inside this window ties the value to the text quoted
    around it: a quote that pairs a label with a number from another line matches the page only
    approximately, and its best window then holds the page's real number, not the quoted one.
    The search is shared with ``quote_match_score`` (``citations.best_quote_match``, cached), so
    the provenance check of one operand searches the page once (v1.0.1; same window as v1.0.0).
    """
    return best_quote_match(quote, page_text)[1]


# v1.4.0, condition C7: a table row quoted with other columns' cells left out. Readers often quote a row label and
# the one cell they use ("Accounts payable 2,746.2") where the page row prints every column ("Accounts payable
# 2,463.5 2,746.2"). Such a quote is not verbatim, so the fuzzy match alone refuses it, or matches a window holding
# another column's number. It is accepted when the page has the quote's label words exactly, as the row's whole label
# (from the start of a text line, not the continuation of a label wrapped from a words-only line above), followed on the same text line only by number cells,
# currency signs, dashes or dot leaders, among which the quote's own cells occur exactly and in the same order (on the
# next line only when the label ends its line). Any word between the label and the value (another row's label, an
# ellipsis over text) refuses it. Like every other check, this verifies where the value is printed, not its period.
ROW_MAX_CELL_TOKENS = 16  # cell tokens scanned after the label: about 5 columns with currency signs and footnote marks
_LEADER = re.compile(r"\.+|…")
_CELL_TOKEN = re.compile(r"[$€£¥]?\(?[+\-−–—]?[$€£¥]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)%?\)?%?|[$€£¥%]|[\-−–—]+|\.+|…")


def _is_cell(token: str) -> bool:
    return bool(_CELL_TOKEN.fullmatch(token))


def _cell_number(token: str) -> str | None:
    """A cell token without currency signs (sign, parentheses and percent kept); None for a sign, dash or leader."""
    core = token.strip("$€£¥")
    return core if any(c.isdigit() for c in core) else None


def row_aligned_quote(quote: str, page_text: str) -> str | None:
    """The page row a "label + some cells" quote comes from, or None (C7; see above)."""
    q = normalize_evidence_text(quote).split()
    split = 0
    while split < len(q) and not _is_cell(q[split]):
        split += 1
    label, cells = q[:split], [n for n in (_cell_number(t) for t in q[split:]) if n is not None]
    if not label or not cells or any(not _is_cell(t) for t in q[split:]) or not any(c.isalpha() for c in "".join(label)):
        return None
    if len(q) > QUOTE_FUZZY_MAX_WORDS:
        return None
    page, line_of, lines = [], [], []  # page tokens, the text line each is on, and each line's tokens
    for number, line in enumerate(str(page_text).splitlines()):
        tokens = normalize_evidence_text(line).split()
        page += tokens
        line_of += [number] * len(tokens)
        lines.append(tokens)

    def continues_a_label(line: int) -> bool:  # a words-only line just above, not a "Section:" header: a wrapped label
        previous = next((lines[i] for i in range(line - 1, -1, -1) if lines[i]), None)
        return bool(previous) and not any(_is_cell(t) for t in previous) and not previous[-1].endswith(":")
    n = len(label)
    for start in range(len(page) - n + 1):
        if page[start:start + n] != label or (start > 0 and line_of[start - 1] == line_of[start]) \
                or continues_a_label(line_of[start]):
            continue  # the row's whole label: from the start of its line, not the end of a wrapped one ("Sales" vs "Cost of sales")
        end = start + n
        # The cells on the line where the label ends; on the next line only if the label ends its line.
        if end == len(page):
            continue
        row_line = line_of[end]  # the label's line, or the next line with text when the label ends its line
        run, counted = [], 0
        for index in range(end, len(page)):
            if line_of[index] != row_line or not _is_cell(page[index]) or counted == ROW_MAX_CELL_TOKENS:
                break
            run.append(page[index])
            counted += not _LEADER.fullmatch(page[index])  # dot leaders do not count: they are not cells
        numbers, position = [_cell_number(t) for t in run], 0
        for cell in cells:  # the quote's cells, in order, each equal to one of the row's cells
            while position < len(numbers) and numbers[position] != cell:
                position += 1
            if position == len(numbers):
                break
            position += 1
        else:
            return " ".join(page[start:end + len(run)])
    return None


# --- expression checking and evaluation ---------------------------------------------------------


class _Refused(Exception):
    """An expression or unit problem found while checking the tree; becomes a refusal reason."""


@dataclass(frozen=True)
class _Dim:
    """A unit as exponents of base dimensions, plus a tag for dimensionless quantities."""

    exponents: tuple[tuple[str, int], ...] = ()
    tag: str = "literal"  # dimensionless only: "percent", "ratio", "literal" (a numeric constant) or "derived"

    @staticmethod
    def of(unit: str) -> "_Dim":
        if unit in DIMENSIONLESS_UNITS:
            return _Dim((), unit)
        return _Dim(((unit, 1),), "")

    @property
    def dimensionless(self) -> bool:
        return not self.exponents

    def combine(self, other: "_Dim", sign: int) -> "_Dim":
        exps = dict(self.exponents)
        for base, power in other.exponents:
            exps[base] = exps.get(base, 0) + sign * power
        exps = tuple(sorted((base, power) for base, power in exps.items() if power))
        if exps:
            return _Dim(exps, "")
        tags = {self.tag, other.tag} - {"", "literal"}
        if not self.dimensionless or not other.dimensionless:
            return _Dim((), "ratio")  # e.g. USD / USD
        if not tags:
            return _Dim((), "literal")
        if len(tags) == 1:
            tag = tags.pop()
            if tag == "percent" and sign == -1 and self.tag == other.tag == "percent":
                return _Dim((), "ratio")  # percent / percent
            if tag == "percent" and sign == 1 and self.tag == other.tag == "percent":
                return _Dim((), "derived")  # percent * percent
            return _Dim((), tag)
        return _Dim((), "derived")

    def name(self) -> str:
        if not self.exponents:
            return "ratio" if self.tag in ("literal", "") else self.tag
        exps = dict(self.exponents)
        if len(exps) == 1:
            (base, power), = exps.items()
            if power == 1:
                return base
        currencies = [base for base in exps if base in CURRENCIES]
        if len(exps) == 2 and currencies and exps[currencies[0]] == 1 and exps.get("shares") == -1:
            return f"{currencies[0]} per share"
        return "derived"


_OPERATORS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
_PRECEDENCE = {ast.Add: 1, ast.Sub: 1, ast.Mult: 2, ast.Div: 2}


def parse_expression(text: Any, names: Collection[str], *, allow_literals: bool = True) -> tuple[ast.Expression, list[str]]:
    """Parse and whitelist-check an expression; returns (tree, flags). Raises _Refused."""
    if not isinstance(text, str) or not text.strip():
        raise _Refused("the expression is empty")
    if len(text) > MAX_EXPRESSION_CHARS:
        raise _Refused(f"the expression has {len(text)} characters; the limit is {MAX_EXPRESSION_CHARS}")
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except (SyntaxError, ValueError) as error:
        raise _Refused(f"the expression is not valid arithmetic ({error.__class__.__name__})") from None
    flags: list[str] = []
    value_nodes = 0

    def visit(node: ast.AST, depth: int) -> None:
        nonlocal value_nodes
        if depth > MAX_DEPTH:
            raise _Refused(f"the expression is nested deeper than {MAX_DEPTH} levels")
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            value_nodes += 1
            visit(node.left, depth + 1)
            visit(node.right, depth + 1)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value_nodes += 1
            visit(node.operand, depth + 1)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            value_nodes += 1
            if node.id not in names:
                raise _Refused(f"unknown name {node.id!r} in the expression (use operand ids: {sorted(names)})")
        elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value_nodes += 1
            if not allow_literals:
                raise _Refused("numeric literals are not allowed here")
            literal = f"numeric literal {node.value!r} used"
            if literal not in flags:
                flags.append(literal)
        else:
            raise _Refused(f"{type(node).__name__} is not allowed: only + - * /, parentheses, operand ids and numbers")
        if value_nodes > MAX_VALUE_NODES:
            raise _Refused(f"the expression has more than {MAX_VALUE_NODES} terms")

    visit(tree.body, 1)
    return tree, flags


class _Evaluator:
    """Walks a whitelisted tree. ``dims`` checks units without arithmetic; ``value`` computes in Decimal."""

    def __init__(self, quantities: Mapping[str, tuple[Decimal, _Dim]]):
        self.quantities = quantities
        self.percent_with_money = False

    def dims(self, node: ast.AST) -> _Dim:
        if isinstance(node, ast.Expression):
            return self.dims(node.body)
        if isinstance(node, ast.Name):
            return self.quantities[node.id][1]
        if isinstance(node, ast.Constant):
            return _Dim((), "literal")
        if isinstance(node, ast.UnaryOp):
            return self.dims(node.operand)
        left, right = self.dims(node.left), self.dims(node.right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if left.exponents != right.exponents:
                raise _Refused(f"cannot add or subtract {left.name()} and {right.name()}")
            if left.dimensionless:
                tags = {left.tag, right.tag} - {"literal"}
                if len(tags) > 1:
                    raise _Refused(f"cannot add or subtract {left.name()} and {right.name()}")
                return _Dim((), tags.pop() if tags else "literal")
            return left
        for one, other in ((left, right), (right, left)):
            if one.dimensionless and one.tag == "percent" and not other.dimensionless:
                self.percent_with_money = True
        return left.combine(right, 1 if isinstance(node.op, ast.Mult) else -1)

    def value(self, node: ast.AST) -> Decimal:
        if isinstance(node, ast.Expression):
            return self.value(node.body)
        if isinstance(node, ast.Name):
            return self.quantities[node.id][0]
        if isinstance(node, ast.Constant):
            literal = Decimal(str(node.value))
            if not literal.is_finite():
                raise _Refused("a numeric literal is not finite")
            return literal
        if isinstance(node, ast.UnaryOp):
            operand = self.value(node.operand)
            return -operand if isinstance(node.op, ast.USub) else +operand
        left, right = self.value(node.left), self.value(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if right == 0:
            raise _Refused("division by zero")
        return left / right


def _render(node: ast.AST, leaf) -> str:
    """Infix text of a whitelisted tree, with only the parentheses that precedence needs."""
    if isinstance(node, ast.Expression):
        return _render(node.body, leaf)
    if isinstance(node, (ast.Name, ast.Constant)):
        return leaf(node)
    if isinstance(node, ast.UnaryOp):
        inner = _render(node.operand, leaf)
        if isinstance(node.operand, ast.BinOp):
            inner = f"({inner})"
        return ("-" if isinstance(node.op, ast.USub) else "+") + inner
    precedence = _PRECEDENCE[type(node.op)]

    def side(child: ast.AST, right: bool) -> str:
        text = _render(child, leaf)
        if isinstance(child, ast.BinOp):
            child_precedence = _PRECEDENCE[type(child.op)]
            if child_precedence < precedence or (right and child_precedence == precedence
                                                  and isinstance(node.op, (ast.Sub, ast.Div))):
                return f"({text})"
        return text

    return f"{side(node.left, False)} {_OPERATORS[type(node.op)]} {side(node.right, True)}"


def _format_number(value: Decimal) -> str:
    return f"{value.normalize():,f}" if value != 0 else "0"


def _plain(value: Decimal) -> str:
    return format(value.normalize(), "f") if value != 0 else "0"


# --- the tool ------------------------------------------------------------------------------------


def _refused(calculation_id: str, mode: str, expression, metric, formula: str, checks: list[Check],
             reasons: list[str], flags: list[str], operands: tuple[Operand, ...]) -> CalcResult:
    return CalcResult(calculation_id, "refused", None, None, None, mode, expression, metric,
                      METRICS[metric].definition if metric in METRICS else None, formula, "", tuple(checks),
                      tuple(reasons), tuple(flags), operands)


def calculate(arguments: Mapping[str, Any], *, page_texts: Mapping[int, str], seen_pages: Collection[int],
              calculation_id: str) -> CalcResult:
    """Check, then compute, one proposed calculation. Never raises on model input: it refuses."""
    checks: list[Check] = []
    reasons: list[str] = []
    flags: list[str] = []

    def check(name: str, ok: bool, detail: str) -> bool:
        checks.append(Check(name, bool(ok), detail))
        if not ok:
            reasons.append(detail)
        return bool(ok)

    if not isinstance(arguments, Mapping):
        check("form", False, "the arguments must be a JSON object")
        return _refused(calculation_id, "expression", None, None, "", checks, reasons, flags, ())
    expression, metric_id = arguments.get("expression"), arguments.get("metric")
    mode = "metric" if metric_id is not None else "expression"
    formula = METRICS[metric_id].formula if isinstance(metric_id, str) and metric_id in METRICS else (
        expression if isinstance(expression, str) else "")
    metric_key = metric_id if isinstance(metric_id, str) else None
    expression_text = expression if isinstance(expression, str) else None

    # 1. Form.
    raw_operands = arguments.get("operands")
    operands: list[Operand] = []
    if not isinstance(raw_operands, list) or not 1 <= len(raw_operands) <= MAX_OPERANDS:
        check("form", False, f"give 1 to {MAX_OPERANDS} operands")
    else:
        fields = ("id", "label", "value", "unit", "scale", "period", "page", "quote")
        for index, item in enumerate(raw_operands, 1):
            problems = []
            if not isinstance(item, Mapping):
                check("form", False, f"operand {index} is not an object")
                continue
            if not isinstance(item.get("id"), str) or not OPERAND_ID.fullmatch(item["id"]):
                problems.append("id must match ^[a-z][a-z0-9_]{0,31}$")
            for name in ("label", "value", "period", "quote"):
                if not isinstance(item.get(name), str) or not item[name].strip():
                    problems.append(f"{name} must be a non-empty string")
            if item.get("unit") not in UNITS:
                problems.append(f"unit must be one of {', '.join(UNITS)}")
            if item.get("scale") not in SCALES:
                problems.append(f"scale must be one of {', '.join(SCALES)}")
            page = item.get("page")
            if isinstance(page, bool) or not isinstance(page, int) or page < 1:
                problems.append("page must be a positive integer")
            if problems:
                check("form", False, f"operand {index} ({item.get('id')!r}): " + "; ".join(problems))
                continue
            operands.append(Operand(*(item[name] for name in fields)))
        ids = [operand.id for operand in operands]
        if len(set(ids)) != len(ids):
            check("form", False, f"operand ids must be unique ({ids})")
    if (expression is None) == (metric_id is None):
        check("form", False, "give exactly one of expression and metric")
    if metric_id is not None and (not isinstance(metric_id, str) or metric_id not in METRICS):
        check("form", False, f"unknown metric {metric_id!r} (known: {', '.join(METRICS)})")
    if expression is not None and not isinstance(expression, str):
        check("form", False, "the expression must be a string")
    output_scale = arguments.get("output_scale")
    if output_scale is not None and output_scale not in SCALES:
        check("form", False, f"output_scale must be one of {', '.join(SCALES)} or null")
    decimals = arguments.get("decimals")
    if decimals is not None and (isinstance(decimals, bool) or not isinstance(decimals, int)
                                 or not 0 <= decimals <= MAX_DECIMALS):
        check("form", False, f"decimals must be an integer from 0 to {MAX_DECIMALS}, or null")
    operand_tuple = tuple(operands)
    if reasons:
        return _refused(calculation_id, mode, expression_text, metric_key, formula, checks, reasons, flags, operand_tuple)

    # 2. Values.
    values: dict[str, Decimal] = {}
    for operand in operands:
        try:
            number, percent_sign = parse_value(operand.value)
        except ValueError as error:
            check(f"value:{operand.id}", False, str(error))
            continue
        if percent_sign and operand.unit != "percent":
            check(f"value:{operand.id}", False, f"{operand.id}: the value has a % sign but the unit is {operand.unit}")
            continue
        if operand.unit not in SCALED_UNITS and operand.scale != "units":
            check(f"scale:{operand.id}", False, f"{operand.id}: {operand.unit} values take scale 'units', not {operand.scale}")
            continue
        values[operand.id] = number
        check(f"value:{operand.id}", True, f"{operand.id} = {number} {operand.unit} ({operand.scale})")

    # 3. Provenance.
    seen = set(seen_pages)
    for operand in operands:
        tag = f"{operand.id} (p.{operand.page})"
        if not check(f"page_seen:{operand.id}", operand.page in seen,
                     f"{tag}: page {operand.page} has not been seen in this episode" if operand.page not in seen
                     else f"{tag}: page seen"):
            continue
        text = page_texts.get(operand.page) or ""
        if not check(f"page_text:{operand.id}", bool(text.strip()),
                     f"no text for page {operand.page}: cannot verify {operand.id}; use zoom_region/extract_text"
                     if not text.strip() else f"{tag}: page text available"):
            continue
        match = bounded_quote_match(operand.quote, text)
        score, window = match if match is not None else (0.0, "")
        magnitude = _canonical_magnitude(values[operand.id]) if operand.id in values else None
        in_quote = magnitude is not None and magnitude in _magnitude_forms(operand.quote)
        in_page = magnitude is not None and magnitude in _magnitude_forms(text)
        tied = in_quote and in_page and magnitude in _magnitude_forms(window)  # as in v1.3.0
        quote_ok = match is not None and score >= QUOTE_THRESHOLD
        # v1.4.0, C7: a row quoted with other columns left out, tried only when v1.3.0's checks would refuse.
        row = row_aligned_quote(operand.quote, text) if in_quote and in_page and not (quote_ok and tied) else None
        if row is not None and magnitude not in _magnitude_forms(row):
            row = None
        if row is not None:
            check(f"quote:{operand.id}", True,
                  f"{tag}: quote found on the page as a table row with other columns left out ({row[:120]!r})")
            flags.append(f"{operand.id}: quoted from a table row with other columns left out (p.{operand.page}: "
                         f"{row[:120]!r}); check the column")
        elif match is None:  # v1.1.0, C1: a long quote is checked only when verbatim
            check(f"quote:{operand.id}", False,
                  f"{tag}: the quote has {len(operand.quote.split())} words and is not verbatim on page {operand.page}; "
                  f"quote at most {QUOTE_FUZZY_MAX_WORDS} words, copied exactly from the line that prints the value")
        else:
            check(f"quote:{operand.id}", score >= QUOTE_THRESHOLD,
                  f"{tag}: quote found on the page (match {score:.2f})" if score >= QUOTE_THRESHOLD
                  else f"{tag}: the quote is not on page {operand.page} (match {score:.2f} < {QUOTE_THRESHOLD})")
        if operand.id in values:
            check(f"value_in_quote:{operand.id}", in_quote,
                  f"{tag}: {operand.value} occurs in the quote" if in_quote
                  else f"{tag}: the value {operand.value} does not occur in the quote")
            check(f"value_on_page:{operand.id}", in_page,
                  f"{tag}: {operand.value} occurs on page {operand.page}" if in_page
                  else f"{tag}: the value {operand.value} does not occur on page {operand.page}")
            if in_quote and in_page:
                # The value must sit where the quote matches the page, not merely somewhere on the page.
                if row is not None:
                    check(f"value_at_quote:{operand.id}", True, f"{tag}: {operand.value} is in the quoted row")
                else:
                    check(f"value_at_quote:{operand.id}", tied,
                          f"{tag}: {operand.value} is in the page text the quote matches" if tied
                          else f"{tag}: on page {operand.page}, the text matching the quote does not contain "
                               f"{operand.value} (it reads: {window[:120]!r}); quote the line that prints the value")
                # The sign. A negative value must be printed negative in the quote: a sign cannot be invented.
                # A value printed negative may be used as a positive magnitude (expenses are often printed in
                # parentheses and enter formulas as amounts); that use is flagged for the reader.
                printed = _printed_signs(operand.quote, magnitude)
                negative = values[operand.id] < 0
                signed = not negative or not printed or "negative" in printed
                check(f"sign:{operand.id}", signed,
                      f"{tag}: sign as printed" if signed
                      else f"{tag}: the value is negative but the quote prints {magnitude} as positive; "
                           "give the value exactly as printed")
                if not negative and printed == {"negative"}:
                    flags.append(f"{operand.id}: printed as negative ({operand.value} used as a positive amount)")

    # 4. Currencies and periods.
    currencies = sorted({operand.unit for operand in operands if operand.unit in CURRENCIES})
    check("currency", len(currencies) <= 1,
          f"one currency: {currencies[0]}" if len(currencies) == 1 else
          ("no currency" if not currencies else f"mixed currencies {currencies}: convert outside the calculator first"))
    period_of = {operand.id: " ".join(operand.period.split()).upper() for operand in operands}

    # 5. Expression or metric: whitelist, roles, periods, units (no arithmetic yet).
    leaf_ids: dict[str, str] = {}  # name in the tree -> operand id
    tree = None
    metric = METRICS[metric_id] if metric_id is not None else None
    try:
        if metric is None:
            tree, literal_flags = parse_expression(expression, {operand.id for operand in operands})
            flags += literal_flags
            leaf_ids = {operand.id: operand.id for operand in operands}
            used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
            if not used:
                raise _Refused("the expression uses no operand: a calculation must start from values quoted from the document")
            for operand in operands:
                if operand.id not in used:
                    flags.append(f"operand {operand.id} is not used by the expression")
            if arguments.get("roles"):
                flags.append("roles are ignored for an expression")
            periods = {period_of[name] for name in used}
            if len(periods) <= 1:
                check("periods", True, f"one period: {next(iter(periods))}")
            else:
                # Deviation D1 (fin_eval_v1): a free expression may combine periods (e.g. an average balance over
                # a year's flow) when every operand it uses names its year; the alignment is shown for the user.
                unlabelled = sorted(name for name in used if not _PERIOD_YEAR.search(period_of[name]))
                if check("periods", not unlabelled,
                         f"the expression mixes periods {sorted(periods)} and every operand names its year"
                         if not unlabelled else
                         f"the expression mixes periods {sorted(periods)}, but the period of "
                         f"{', '.join(unlabelled)} names no year: across periods, give each operand's period with "
                         "its 4-digit year (e.g. FY2017 or 2017-12-31), or use a registry metric"):
                    flags.append("the formula mixes periods (" + ", ".join(
                        f"{name}: {period_of[name]}" for name in sorted(used)) + "): check that each operand's "
                        "period matches the definition")
        else:
            tree, _ = parse_expression(metric.formula, set(metric.roles))
            roles = arguments.get("roles")
            assignments: dict[str, str] = {}
            role_problems = []
            if not isinstance(roles, list):
                role_problems.append(f"metric {metric.id} needs roles: {', '.join(metric.roles)}")
            else:
                for item in roles:
                    if not isinstance(item, Mapping) or set(item) != {"role", "operand_id"}:
                        role_problems.append("each role must be {role, operand_id}")
                    elif item["role"] not in metric.roles:
                        role_problems.append(f"{item['role']!r} is not a role of {metric.id} ({', '.join(metric.roles)})")
                    elif item["role"] in assignments:
                        role_problems.append(f"role {item['role']!r} is given twice")
                    elif item["operand_id"] not in period_of:
                        role_problems.append(f"role {item['role']!r} names unknown operand {item['operand_id']!r}")
                    else:
                        assignments[item["role"]] = item["operand_id"]
                missing = [role for role in metric.roles if role not in assignments]
                if missing and not role_problems:
                    role_problems.append(f"roles not filled: {', '.join(missing)}")
            if check("roles", not role_problems, "; ".join(role_problems) if role_problems
                     else ", ".join(f"{role} = {operand}" for role, operand in assignments.items())):
                leaf_ids = assignments
                for operand in operands:
                    if operand.id not in assignments.values():
                        flags.append(f"operand {operand.id} is not used by the metric")
                by_id = {operand.id: operand for operand in operands}
                kind_problems = []
                for role, spec in metric.roles.items():
                    unit = by_id[assignments[role]].unit
                    kind = spec["unit_kind"]
                    if (kind == "currency" and unit not in CURRENCIES) or (kind in ("shares", "count") and unit != kind):
                        kind_problems.append(f"role {role} needs a {kind} value, got {unit}")
                check("role_units", not kind_problems, "; ".join(kind_problems) or "role units match the metric")
                current = {period_of[assignments[r]] for r, spec in metric.roles.items() if spec["period"] == "current"}
                prior = {period_of[assignments[r]] for r, spec in metric.roles.items() if spec["period"] == "prior"}
                problems = []
                if len(current) > 1:
                    problems.append(f"the current-period roles have different periods {sorted(current)}")
                if len(prior) > 1:
                    problems.append(f"the prior-period roles have different periods {sorted(prior)}")
                if current and prior and current & prior:
                    problems.append(f"current and prior roles have the same period {sorted(current & prior)}")
                check("periods", not problems, "; ".join(problems) or
                      ("periods: " + ", ".join(sorted(current)) + (" vs " + ", ".join(sorted(prior)) if prior else "")))
    except _Refused as error:
        check("expression", False, str(error))

    if reasons:
        return _refused(calculation_id, mode, expression_text, metric_key, formula, checks, reasons, flags, operand_tuple)

    by_id = {operand.id: operand for operand in operands}
    with decimal.localcontext(decimal.Context(prec=PRECISION, traps=[decimal.Inexact, decimal.Overflow])):
        # Scaling is exact (a power of ten); the Inexact trap proves it for values of any length.
        try:
            quantities = {name: (values[op_id] * (SCALES[by_id[op_id].scale] if by_id[op_id].unit in SCALED_UNITS else 1),
                                 _Dim.of(by_id[op_id].unit)) for name, op_id in leaf_ids.items()}
        except (decimal.Inexact, decimal.Overflow):
            check("precision", False, f"a value has more than {PRECISION} significant digits")
            return _refused(calculation_id, mode, expression_text, metric_key, formula, checks, reasons, flags,
                            operand_tuple)
    evaluator = _Evaluator(quantities)
    try:
        dim = evaluator.dims(tree)
    except _Refused as error:
        check("units", False, str(error))
        return _refused(calculation_id, mode, expression_text, metric_key, formula, checks, reasons, flags, operand_tuple)
    inferred = dim.name()
    if metric is not None:
        expected = {"ratio": "dimensionless", "percent": "dimensionless", "days": "dimensionless"}.get(metric.result_unit)
        if expected and not dim.dimensionless:
            check("units", False, f"metric {metric.id} expects a {metric.result_unit} but the operands give {inferred}")
            return _refused(calculation_id, mode, expression_text, metric_key, formula, checks, reasons, flags, operand_tuple)
        if metric.result_unit in ("ratio", "percent", "days"):
            unit = metric.result_unit
        else:  # "input", "currency", "currency per share": the dimensional result names the unit
            unit = inferred
    else:
        unit = inferred
        if dim.tag == "derived" or unit == "derived":
            flags.append("the result's unit could not be named: check it")
    check("units", True, f"result unit: {unit}")
    if evaluator.percent_with_money:
        flags.append("a percent value is multiplied or divided with an amount: 12.5% is used as 12.5, check the scaling")

    # 6. Arithmetic, exact, in a local context (rounding and display included).
    def refuse(name: str, detail: str) -> CalcResult:
        check(name, False, detail)
        return _refused(calculation_id, mode, expression_text, metric_key, formula, checks, reasons, flags, operand_tuple)

    with decimal.localcontext() as context:
        context.prec = PRECISION
        try:
            raw = evaluator.value(tree)
            scale = None
            base_units = dict(dim.exponents)
            if (len(base_units) == 1 and next(iter(base_units.values())) == 1 and next(iter(base_units)) in SCALED_UNITS
                    and unit not in ("ratio", "percent", "days")):
                base = next(iter(base_units))
                candidates = [by_id[op_id].scale for op_id in leaf_ids.values() if by_id[op_id].unit == base]
                scale = output_scale or max(candidates or ["units"], key=lambda name: SCALES[name])
                raw = raw / SCALES[scale]
            elif not dim.dimensionless:
                scale = "units"
                if output_scale not in (None, "units"):
                    flags.append(f"output_scale {output_scale} ignored for a {unit} result")
            elif output_scale is not None:
                flags.append(f"output_scale {output_scale} ignored for a {unit} result")

            raw_text = None
            if decimals is not None:
                rounded = raw.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
                raw_text = _plain(raw)
                if rounded != raw:
                    flags.append(f"rounded half-up to {decimals} decimals from {raw_text}")
                result = format(rounded, "f")
            else:
                value = raw
                if raw.normalize().as_tuple().exponent < -DEFAULT_MAX_DECIMALS:
                    value = raw.quantize(Decimal(1).scaleb(-DEFAULT_MAX_DECIMALS), rounding=ROUND_HALF_UP)
                    flags.append(f"rounded half-up to {DEFAULT_MAX_DECIMALS} decimals")
                result = _plain(value)

            def symbol(node: ast.AST) -> str:
                return node.id if isinstance(node, ast.Name) else _plain(Decimal(str(node.value)))

            def substituted_leaf(node: ast.AST) -> str:
                if isinstance(node, ast.Constant):
                    return _plain(Decimal(str(node.value)))
                value, quantity_dim = quantities[node.id]
                text = _format_number(value)
                return f"({text} {quantity_dim.name()})" if value < 0 else f"{text} {quantity_dim.name()}"

            formula_text, substituted = _render(tree, symbol), _render(tree, substituted_leaf)
        except _Refused as error:
            return refuse("arithmetic", str(error))
        except (ArithmeticError, RecursionError) as error:
            return refuse("arithmetic", f"arithmetic error: {type(error).__name__}")

    if metric is None:
        flags.insert(0, MODEL_FORMULA_FLAG)
    check("arithmetic", True, "computed exactly with Decimal")
    return CalcResult(
        calculation_id=calculation_id,
        status="ok",
        result=result,
        unit=unit,
        scale=scale,
        mode=mode,
        expression=expression_text,
        metric=metric_key,
        definition=(f"{metric.definition} Convention: {metric.convention}" if metric else None),
        formula=formula_text,
        substituted=substituted,
        checks=tuple(checks),
        reasons=(),
        flags=tuple(flags),
        operands=operand_tuple,
        raw_result=raw_text,
    )
