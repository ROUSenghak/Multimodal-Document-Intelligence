"""The deterministic calculator: exact results, every refusal path, the registry and the tool schema.

Offline and model-free: page texts are small inline strings, operands are written by hand.
"""

import json
import random
from decimal import Decimal
from fractions import Fraction

import pytest

from visualdoc.calculator import (
    CALCULATE_PARAMETERS,
    METRICS,
    MODEL_FORMULA_FLAG,
    SCALES,
    UNITS,
    CalcResult,
    Operand,
    calculate,
    parse_expression,
    parse_value,
)

PAGES = {
    38: ("CONSOLIDATED BALANCE SHEETS (in millions) TOTAL LIABILITIES 41,190 "
         "Long-term debt, excluding current portion 6,692 Current portion of long-term debt 799 "
         "Total Costco stockholders' equity 17,564 Total assets 59,268 Total current assets 29,505 "
         "Total current liabilities 29,441 Accounts payable 16,278"),
    40: ("CONSOLIDATED STATEMENTS OF INCOME (in millions) Net sales 192,052 Merchandise costs (170,684) "
         "Operating income 6,708 Interest expense (171) Income before income taxes 6,680 "
         "Provision for income taxes 1,601 Net income 5,079 Weighted average shares 443,089 (in thousands)"),
    41: "Net sales 2020 163,220 Total assets 2020 55,556 Effective tax rate 24.0% Gross margin 11.13%",
    50: "Revenue (in thousands) 1,250 Other revenue (in millions) 3 Euro revenue EUR 900",
    60: "",  # an image-only page whose OCR found nothing
}
SEEN = {38, 40, 41, 50, 60}


def op(id, value, page, quote, *, unit="USD", scale="millions", period="FY2021", label=None):
    return {"id": id, "label": label or id, "value": value, "unit": unit, "scale": scale, "period": period,
            "page": page, "quote": quote}


TL = op("tl", "41,190", 38, "TOTAL LIABILITIES 41,190")
LTD = op("ltd", "6,692", 38, "Long-term debt, excluding current portion 6,692")
CUR = op("cur", "799", 38, "Current portion of long-term debt 799")
TA = op("ta", "59,268", 38, "Total assets 59,268")
EQ = op("eq", "17,564", 38, "Total Costco stockholders' equity 17,564")
NS = op("ns", "192,052", 40, "Net sales 192,052")
NI = op("ni", "5,079", 40, "Net income 5,079")
OI = op("oi", "6,708", 40, "Operating income 6,708")
MC = op("mc", "(170,684)", 40, "Merchandise costs (170,684)")
NS_PRIOR = op("ns_prior", "163,220", 41, "Net sales 2020 163,220", period="FY2020")


def run(operands, *, expression=None, metric=None, roles=None, output_scale=None, decimals=None,
        seen=SEEN, pages=PAGES, cid="c1") -> CalcResult:
    arguments = {"operands": operands, "expression": expression, "metric": metric, "roles": roles,
                 "output_scale": output_scale, "decimals": decimals}
    return calculate(arguments, page_texts=pages, seen_pages=seen, calculation_id=cid)


def roles(**pairs):
    return [{"role": role, "operand_id": operand} for role, operand in pairs.items()]


def refused(result: CalcResult, fragment: str) -> None:
    assert result.status == "refused" and result.result is None, result
    assert any(fragment in reason for reason in result.reasons), result.reasons


# --- exact results ---------------------------------------------------------------------------------


@pytest.mark.parametrize("operands, kwargs, expected, unit, scale", [
    # a ratio of two amounts in the same currency, rounded half-up
    ([LTD, CUR, TL], {"expression": "(ltd + cur) / tl", "decimals": 3}, "0.182", "ratio", None),
    # an amount: the scale of the operands is kept
    ([LTD, CUR], {"expression": "ltd + cur"}, "7491", "USD", "millions"),
    # the same amount in another output scale
    ([LTD, CUR], {"expression": "ltd + cur", "output_scale": "billions"}, "7.491", "USD", "billions"),
    # a parenthesised negative is negative: net sales + merchandise costs = gross profit
    ([NS, MC], {"expression": "ns + mc"}, "21368", "USD", "millions"),
    # registry metrics
    ([NI, NS], {"metric": "net_margin", "roles": roles(net_income="ni", revenue="ns"), "decimals": 2}, "2.64", "percent", None),
    ([NI, TA], {"metric": "return_on_assets", "roles": roles(net_income="ni", total_assets="ta"), "decimals": 1}, "8.6", "percent", None),
    ([LTD, EQ], {"metric": "debt_to_equity", "roles": roles(total_debt="ltd", total_equity="eq"), "decimals": 3}, "0.381", "ratio", None),
    ([NS, NS_PRIOR], {"metric": "percent_change", "roles": roles(current="ns", prior="ns_prior"), "decimals": 1}, "17.7", "percent", None),
    ([NS, NS_PRIOR], {"metric": "change", "roles": roles(current="ns", prior="ns_prior")}, "28832", "USD", "millions"),
    ([NS, NS_PRIOR], {"metric": "average", "roles": roles(current="ns", prior="ns_prior")}, "177636", "USD", "millions"),
])
def test_exact_results(operands, kwargs, expected, unit, scale):
    result = run(operands, **kwargs)
    assert result.status == "ok", result.reasons
    assert (result.result, result.unit, result.scale) == (expected, unit, scale)
    assert all(check.ok for check in result.checks)
    json.dumps(result.to_dict())  # JSON-safe


def test_scales_are_normalised_before_arithmetic():
    thousands = op("a", "1,250", 50, "Revenue (in thousands) 1,250", scale="thousands")
    millions = op("b", "3", 50, "Other revenue (in millions) 3", scale="millions")
    result = run([thousands, millions], expression="a + b")
    assert (result.result, result.unit, result.scale) == ("4.25", "USD", "millions")
    assert result.substituted == "1,250,000 USD + 3,000,000 USD"


def test_eps_is_currency_per_share_with_scales_applied():
    shares = op("sh", "443,089", 40, "Weighted average shares 443,089", unit="shares", scale="thousands")
    result = run([NI, shares], metric="eps", roles=roles(net_income="ni", weighted_average_shares="sh"), decimals=2)
    assert (result.result, result.unit, result.scale) == ("11.46", "USD per share", "units")


def test_days_payable_outstanding_states_its_convention():
    ap = op("ap", "16,278", 38, "Accounts payable 16,278")
    cogs = op("cogs", "170,684", 40, "Merchandise costs (170,684)")
    result = run([ap, cogs], metric="days_payable_outstanding",
                 roles=roles(accounts_payable="ap", cost_of_sales="cogs"), decimals=2)
    assert (result.result, result.unit) == ("34.81", "days")
    assert "Ending accounts payable" in result.definition and MODEL_FORMULA_FLAG not in result.flags


def test_rounding_is_half_up_including_the_half_case():
    a = op("a", "1,250", 50, "Revenue (in thousands) 1,250", scale="thousands", unit="count")
    b = op("b", "3", 50, "Other revenue (in millions) 3", scale="units", unit="count")
    # 1,250,000 / 3 = 416666.666...; and an exact .5 case: 1,250,000 / 8 * ... via literals
    assert run([a, b], expression="a / b", decimals=2).result == "416666.67"
    rate = op("r", "1.2505", 70, "Rate 1.2505", unit="ratio", scale="units")
    half = run([rate], expression="r - 1.25", decimals=3, pages={70: "Rate 1.2505"}, seen={70})  # 0.0005 -> 0.001
    assert half.status == "ok" and half.result == "0.001" and half.raw_result == "0.0005"
    assert "numeric literal 1.25 used" in half.flags
    down = run([rate], expression="1.25 - r", decimals=3, pages={70: "Rate 1.2505"}, seen={70})  # -0.0005 -> -0.001
    assert down.result == "-0.001"
    # a literal cannot be added to an amount: it has no unit
    refused(run([a], expression="a - 1"), "cannot add or subtract count and ratio")


def test_exact_result_is_capped_at_twelve_decimals_and_flagged():
    result = run([LTD, TL], expression="ltd / tl")
    assert result.result == "0.162466618111" and "rounded half-up to 12 decimals" in result.flags


def test_model_formulas_are_flagged_and_registry_metrics_are_not():
    assert MODEL_FORMULA_FLAG in run([LTD, CUR], expression="ltd + cur").flags
    metric = run([NI, NS], metric="net_margin", roles=roles(net_income="ni", revenue="ns"))
    assert MODEL_FORMULA_FLAG not in metric.flags and metric.definition.startswith("Net income divided by revenue")


def test_percent_values_are_used_as_stated():
    rate = op("rate", "24.0%", 41, "Effective tax rate 24.0%", unit="percent", scale="units")
    pretax = op("pt", "6,680", 40, "Income before income taxes 6,680")
    result = run([rate, pretax], expression="pt * rate / 100")
    assert result.status == "ok" and result.result == "1603.2" and result.unit == "USD"
    assert any("percent value is multiplied" in flag for flag in result.flags)


def test_tool_text_tells_the_model_how_to_finish_or_why_it_was_refused():
    ok = run([LTD, CUR], expression="ltd + cur", cid="c7")
    assert 'calculation_id "c7"' in ok.tool_text() and "7491" in ok.tool_text()
    bad = run([LTD], expression="ltd / 0", cid="c8")
    assert bad.tool_text().startswith("calculation c8: REFUSED") and "division by zero" in bad.tool_text()


# --- refusals ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("expression, fragment", [
    ("__import__('os').system('ls')", "not allowed"),
    ("abs(ltd)", "Call is not allowed"),
    ("ltd.real", "Attribute is not allowed"),
    ("ltd ** 2", "only + - * /"),
    ("ltd // 2", "only + - * /"),
    ("ltd % 2", "only + - * /"),
    ("ltd > cur", "Compare is not allowed"),
    ("(lambda: 1)()", "not allowed"),
    ("[ltd][0]", "not allowed"),
    ("'7491'", "Constant is not allowed"),
    ("True + ltd", "Constant is not allowed"),
    ("ltd + undefined", "unknown name 'undefined'"),
    ("ltd +", "not valid arithmetic"),
    ("ltd; cur", "not valid arithmetic"),
    ("ltd + " * 40 + "cur", "characters; the limit is 200"),
    ("(" * 11 + "ltd" + ")" * 11 + " + cur", ""),  # parentheses alone do not nest the tree
    ("-" * 12 + "ltd", "nested deeper than 10"),
    ("+".join(["(ltd+ltd)"] * 8).join(["(", ")"]) + "+" + "+".join(["(cur+cur)"] * 8).join(["(", ")"]), "more than 30 terms"),
    ("", "empty"),
])
def test_forbidden_or_malformed_expressions_are_refused(expression, fragment):
    result = run([LTD, CUR], expression=expression)
    if fragment == "":
        assert result.status == "ok"  # redundant parentheses are fine
    else:
        refused(result, fragment)


def test_mixed_currencies_are_refused_even_in_a_ratio():
    euros = op("eur", "900", 50, "Euro revenue EUR 900", unit="EUR")
    refused(run([NS, euros], expression="eur / ns"), "mixed currencies")


def test_adding_different_units_is_refused():
    shares = op("sh", "443,089", 40, "Weighted average shares 443,089", unit="shares", scale="thousands")
    refused(run([NI, shares], expression="ni + sh"), "cannot add or subtract USD and shares")
    rate = op("rate", "24.0%", 41, "Effective tax rate 24.0%", unit="percent", scale="units")
    refused(run([NI, rate], expression="ni - rate"), "cannot add or subtract USD and percent")
    margin = op("gm", "11.13%", 41, "Gross margin 11.13%", unit="percent", scale="units")
    ratio = op("r", "24.0", 41, "Effective tax rate 24.0%", unit="ratio", scale="units")
    refused(run([margin, ratio], expression="gm + r"), "cannot add or subtract percent and ratio")


# --- cross-period expressions (deviation D1 of fin_eval_v1) ------------------------------------------
# The fin_eval smoke (2026-11-27, development question financebench_id_06655, AMAZON_2017_10K) found every
# operand of Amazon's FY2017 DPO with valid quotes, but the calculator refused the question's own formula
# because it mixes year-end balances with a year's flow. Reference answer: 93.86.

AMZN = {
    38: ("CONSOLIDATED STATEMENTS OF OPERATIONS (in millions) Year Ended December 31, 2015 2016 2017 "
         "Total net sales 107,006 135,987 177,866 Cost of sales 71,651 88,265 111,934"),
    40: ("CONSOLIDATED BALANCE SHEETS (in millions) December 31, 2016 2017 Inventories 11,461 16,047 "
         "Accounts payable $ 25,309 $ 34,616"),
}


def amzn(id, value, page, quote, period):
    return op(id, value, page, quote, period=period)


# The operands exactly as the agent sent them in the smoke run (call 4, calculation c1).
DPO_OPERANDS = [
    amzn("ap16", "25,309", 40, "Accounts payable $ 25,309", "FY2016 year-end"),
    amzn("ap17", "34,616", 40, "Accounts payable $ 25,309 $ 34,616", "FY2017 year-end"),
    amzn("inv16", "11,461", 40, "Inventories 11,461", "FY2016 year-end"),
    amzn("inv17", "16,047", 40, "Inventories 11,461 16,047", "FY2017 year-end"),
    amzn("cogs17", "111,934", 38, "Cost of sales 71,651 88,265 111,934", "FY2017"),
]
DPO_EXPRESSION = "365 * ((ap16 + ap17) / 2) / (cogs17 + (inv17 - inv16))"


def test_regression_smoke_dpo_mixing_year_end_balances_and_a_flow_is_computed():
    result = run(DPO_OPERANDS, expression=DPO_EXPRESSION, decimals=2, pages=AMZN, seen={38, 40})
    assert result.ok, result.reasons
    assert (result.result, result.unit, result.scale) == ("93.86", "ratio", None)
    assert result.flags[0] == MODEL_FORMULA_FLAG
    mix = [flag for flag in result.flags if flag.startswith("the formula mixes periods")]
    assert len(mix) == 1 and "ap16: FY2016 YEAR-END" in mix[0] and "cogs17: FY2017" in mix[0]
    assert next(c for c in result.checks if c.name == "periods").ok


def test_regression_smoke_period_labels_as_sent_on_later_calls_are_also_accepted():
    # Calls 5 and 6 of the same episode labelled the periods "2016-12-31" / "FY2016"; both name a year.
    for labels in (("2016-12-31", "2017-12-31", "FY2017"), ("FY2016", "FY2017", "FY2017")):
        operands = [dict(o, period=labels[0] if o["id"].endswith("16") else labels[1]) for o in DPO_OPERANDS[:4]]
        operands.append(dict(DPO_OPERANDS[4], period=labels[2]))
        assert run(operands, expression=DPO_EXPRESSION, decimals=2, pages=AMZN, seen={38, 40}).result == "93.86"


def test_a_free_expression_across_years_computes_a_growth_rate():
    result = run([NS, NS_PRIOR], expression="(ns - ns_prior) / ns_prior * 100", decimals=1)
    assert (result.status, result.result, result.unit) == ("ok", "17.7", "ratio")
    assert any(flag.startswith("the formula mixes periods") for flag in result.flags)


def test_a_one_period_expression_has_no_period_flag():
    result = run([LTD, CUR, TL], expression="(ltd + cur) / tl", decimals=3)
    assert result.ok and not any("mixes periods" in flag for flag in result.flags)


@pytest.mark.parametrize("period", ["current year", "prior", "FY17", "Q4", "year-end", "20171"])
def test_a_cross_period_expression_needs_every_period_to_name_its_year(period):
    prior = dict(NS_PRIOR, period=period)
    refused(run([NS, prior], expression="(ns - ns_prior) / ns_prior * 100"), "names no year")


def test_cross_period_expressions_keep_every_other_check():
    prior = NS_PRIOR
    # provenance: quote not on its page, value not in its quote, page not seen
    refused(run([NS, dict(prior, quote="Net sales 2020 999,999")], expression="ns - ns_prior"), "the quote is not on page")
    refused(run([NS, dict(prior, value="163,221")], expression="ns - ns_prior"), "does not occur in the quote")
    refused(run([NS, prior], expression="ns - ns_prior", seen={38, 40}), "page 41 has not been seen")
    # units and currencies across periods
    euros = op("eur", "900", 50, "Euro revenue EUR 900", unit="EUR", period="FY2020")
    refused(run([NS, euros], expression="ns - eur"), "mixed currencies")
    shares = op("sh", "443,089", 40, "Weighted average shares 443,089", unit="shares", scale="thousands",
                period="FY2020")
    refused(run([NS, shares], expression="ns - sh"), "cannot add or subtract USD and shares")
    # a percent value at a non-unit scale is still refused
    rate = op("rate", "24.0%", 41, "Effective tax rate 24.0%", unit="percent", scale="millions", period="FY2020")
    refused(run([NS, rate], expression="ns * rate"), "percent values take scale 'units'")
    # an empty period is still a form error
    refused(run([NS, dict(prior, period="  ")], expression="ns - ns_prior"), "period must be a non-empty string")


def test_the_dpo_registry_metric_keeps_its_ending_balance_convention():
    # The registry is unchanged: its DPO takes ending AP and cost of sales of one period.
    result = run([DPO_OPERANDS[1], DPO_OPERANDS[4]], metric="days_payable_outstanding",
                 roles=roles(accounts_payable="ap17", cost_of_sales="cogs17"), decimals=2, pages=AMZN, seen={38, 40})
    refused(result, "current-period roles have different periods")


def test_metric_period_roles_are_enforced():
    same = op("ns_prior", "163,220", 41, "Net sales 2020 163,220", period="FY2021")
    refused(run([NS, same], metric="percent_change", roles=roles(current="ns", prior="ns_prior")),
            "current and prior roles have the same period")
    refused(run([NI, NS_PRIOR], metric="net_margin", roles=roles(net_income="ni", revenue="ns_prior")),
            "current-period roles have different periods")


def test_metric_roles_must_be_complete_known_and_of_the_right_kind():
    refused(run([NI, NS], metric="net_margin", roles=None), "needs roles")
    refused(run([NI, NS], metric="net_margin", roles=roles(net_income="ni")), "roles not filled: revenue")
    refused(run([NI, NS], metric="net_margin", roles=roles(net_income="ni", sales="ns")), "'sales' is not a role")
    refused(run([NI, NS], metric="net_margin", roles=roles(net_income="ni", revenue="zz")), "unknown operand 'zz'")
    shares = op("sh", "443,089", 40, "Weighted average shares 443,089", unit="shares", scale="thousands")
    refused(run([NI, shares], metric="net_margin", roles=roles(net_income="ni", revenue="sh")),
            "role revenue needs a currency value, got shares")
    refused(run([NI, NS], metric="no_such_metric", roles=None), "unknown metric")


@pytest.mark.parametrize("operand, seen, fragment", [
    (LTD, {40}, "has not been seen"),  # neither operand's page has been seen
    (op("ltd", "6,692", 38, "Long-term debt including leases 6,692 and other items"), SEEN, "the quote is not on page 38"),
    (op("ltd", "6,692", 38, "TOTAL LIABILITIES 41,190"), SEEN, "does not occur in the quote"),
    (op("ltd", "6,693", 38, "Long-term debt, excluding current portion 6,692"), SEEN, "does not occur in the quote"),
    (op("x", "12", 60, "anything 12"), SEEN, "no text for page 60"),
    (op("x", "12", 99, "anything 12"), {99}, "no text for page 99"),
])
def test_provenance_failures_are_refused(operand, seen, fragment):
    refused(run([operand, CUR], expression=f"{operand['id']} + cur", seen=seen if seen == {40} else seen | {38}), fragment)


def test_a_value_in_the_quote_but_not_on_the_page_is_refused():
    pages = {**PAGES, 38: PAGES[38] + " (the quote below is matched loosely)"}
    quote = "Long-term debt, excluding current portion 6,692"
    edited = {38: pages[38].replace("6,692", "6,629")}
    refused(run([op("ltd", "6,692", 38, quote), CUR], expression="ltd + cur", pages={**pages, **edited}),
            "does not occur on page 38")


def test_division_by_zero_is_refused():
    zero = op("z", "0", 41, "Net sales 2020 163,220", unit="ratio", scale="units")
    result = run([LTD, zero], expression="ltd / z")
    assert result.status == "refused"  # 0 is not in the quote: refused at provenance already
    refused(run([LTD, CUR], expression="ltd / (cur - cur)"), "division by zero")


@pytest.mark.parametrize("value, fragment", [
    ("about 6,692", "not a number as printed"),
    ("6.692e3", "not a number as printed"),
    ("6,69,2", "not a number as printed"),
    ("-(6,692)", "both parentheses and a sign"),
    ("", "empty"),
    ("1" * 41, "too long"),
])
def test_bad_value_strings_are_refused(value, fragment):
    refused(run([op("ltd", value, 38, "Long-term debt, excluding current portion 6,692"), CUR], expression="ltd + cur"),
            fragment)


def test_percent_sign_needs_the_percent_unit_and_dimensionless_units_take_no_scale():
    refused(run([op("r", "24.0%", 41, "Effective tax rate 24.0%")], expression="r"), "has a % sign")
    refused(run([op("r", "24.0%", 41, "Effective tax rate 24.0%", unit="percent")], expression="r"),
            "take scale 'units'")


def test_form_errors_are_refused():
    refused(run([LTD, {**CUR, "id": "ltd"}], expression="ltd + ltd"), "unique")
    refused(run([{**LTD, "id": "Bad-Id"}], expression="ltd"), "id must match")
    refused(run([{**LTD, "unit": "dollars"}], expression="ltd"), "unit must be one of")
    refused(run([{**LTD, "page": True}], expression="ltd"), "page must be a positive integer")
    refused(run([LTD, CUR], expression="ltd + cur", metric="net_margin"), "exactly one of expression and metric")
    refused(run([LTD, CUR]), "exactly one of expression and metric")
    refused(run([], expression="1"), "give 1 to 8 operands")
    many = [op(f"x{i}", "6,692", 38, "Long-term debt, excluding current portion 6,692") for i in range(9)]
    refused(run(many, expression="x0"), "give 1 to 8 operands")
    refused(run([LTD], expression="ltd", decimals=11), "decimals must be")
    refused(run([LTD], expression="ltd", output_scale="trillions"), "output_scale")
    result = calculate("not a mapping", page_texts=PAGES, seen_pages=SEEN, calculation_id="c9")
    refused(result, "JSON object")


def test_refusals_never_raise_on_hostile_input():
    for arguments in ({"operands": [None, 3, "x"], "expression": 5, "metric": None},
                      {"operands": [{**LTD, "page": "38"}], "expression": None, "metric": ["x"]},
                      {"operands": [LTD], "expression": "1" * 199 + "/0", "metric": None}):
        assert calculate(arguments, page_texts=PAGES, seen_pages=SEEN, calculation_id="h").status == "refused"


# --- value parsing -----------------------------------------------------------------------------------


@pytest.mark.parametrize("text, expected, percent", [
    ("1,234.5", Decimal("1234.5"), False),
    ("(1,234)", Decimal("-1234"), False),
    ("-1,234", Decimal("-1234"), False),
    ("−1,234", Decimal("-1234"), False),
    ("$1,234", Decimal("1234"), False),
    ("$(1,234)", Decimal("-1234"), False),
    ("12.5%", Decimal("12.5"), True),
    (".5", Decimal("0.5"), False),
])
def test_parse_value(text, expected, percent):
    assert parse_value(text) == (expected, percent)


# --- registry and schema ------------------------------------------------------------------------------


def test_every_registry_metric_is_well_formed():
    assert 12 <= len(METRICS) <= 16
    for metric_id, metric in METRICS.items():
        assert metric.id == metric_id and metric.definition and metric.convention and metric.name
        tree, _ = parse_expression(metric.formula, set(metric.roles))
        names = {node.id for node in __import__("ast").walk(tree) if hasattr(node, "id")}
        assert names == set(metric.roles), metric_id
        for spec in metric.roles.values():
            assert spec["unit_kind"] in ("currency", "shares", "count", "any")
            assert spec["period"] in ("current", "prior", "any")
        assert metric.result_unit in ("ratio", "percent", "days", "currency", "currency per share", "input")


def _check_strict(schema, path="$"):
    types = schema.get("type")
    types = types if isinstance(types, list) else [types]
    if "object" in types:
        assert schema.get("additionalProperties") is False, path
        assert sorted(schema["required"]) == sorted(schema["properties"]), path
        for name, child in schema["properties"].items():
            _check_strict(child, f"{path}.{name}")
    if "array" in types:
        _check_strict(schema["items"], f"{path}[]")
    if "enum" in schema:
        nullable = "null" in types
        assert (None in schema["enum"]) == nullable, path


def test_tool_schema_is_strict_mode_valid():
    _check_strict(CALCULATE_PARAMETERS)
    assert set(CALCULATE_PARAMETERS["properties"]["operands"]["items"]["properties"]["unit"]["enum"]) == set(UNITS)
    assert set(CALCULATE_PARAMETERS["properties"]["metric"]["enum"]) == set(METRICS) | {None}
    assert set(CALCULATE_PARAMETERS["properties"]["output_scale"]["enum"]) == set(SCALES) | {None}
    json.dumps(CALCULATE_PARAMETERS)


def test_operand_dataclass_matches_the_schema_fields():
    fields = list(Operand.__dataclass_fields__)
    assert fields == CALCULATE_PARAMETERS["properties"]["operands"]["items"]["required"]


# --- property test: Decimal evaluation equals exact rational arithmetic -------------------------------


def test_random_expressions_equal_a_fraction_reference():
    rng = random.Random(20261127)
    for trial in range(300):
        values = [Decimal(rng.randint(-99_999, 99_999)) / Decimal(10 ** rng.randint(0, 3)) for _ in range(4)]
        values = [value if value != 0 else Decimal(1) for value in values]
        text = " ".join(f"{value:,f}" if value >= 0 else f"({abs(value):,f})" for value in values)
        operands = [op(f"v{i}", f"{value:,f}" if value >= 0 else f"({abs(value):,f})", 38, text,
                       unit="ratio", scale="units") for i, value in enumerate(values)]

        def build(depth):
            if depth == 0 or rng.random() < 0.3:
                return f"v{rng.randrange(4)}"
            return f"({build(depth - 1)} {rng.choice('+-*/')} {build(depth - 1)})"

        expression = build(3)
        fractions = {f"v{i}": Fraction(value) for i, value in enumerate(values)}
        try:
            reference = eval(expression, {"__builtins__": {}}, fractions)  # test oracle only, on generated text
        except ZeroDivisionError:
            assert run(operands, expression=expression, pages={38: text}, seen={38}).status == "refused"
            continue
        result = run(operands, expression=expression, decimals=10, pages={38: text}, seen={38})
        assert result.status == "ok", (expression, result.reasons)
        assert abs(Fraction(Decimal(result.result)) - reference) <= Fraction(1, 2 * 10 ** 10) + Fraction(1, 10 ** 20), expression
