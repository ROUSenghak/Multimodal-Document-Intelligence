"""v1.4.0, condition C7: a table row quoted with other columns' cells left out (calculator provenance)."""

import pytest

from visualdoc.calculator import calculate, row_aligned_quote

PAGE = """CONSOLIDATED BALANCE SHEETS
Current assets:
Accounts payable                $ 2,463.5   $ 2,746.2
Inventories                       1,577.1     1,642.2
Americas                        $ 21,856    $ 21,648
Discount rate . . . . . . . . . . . . . . . . . . . . . 2.2% 2.1% 1.9%
Cost of sales                    (4,078.2)    (60.8)    (4,345.7)   (60.6)
Cost of
sales restated                   (1,111.1)    (2,222.2)
Capital expenditures, net of
construction payable             (1,201,113)  (1,486,843)
Total                              100         200
45% 50%
Net income                         300         400
Revenues
Product                            700         800
Many columns 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 9,521
"""


def run(quote, value, unit="USD", page=1, text=PAGE):
    operand = {"id": "x", "label": "x", "value": value, "unit": unit, "scale": "millions" if unit == "USD" else "units",
               "period": "FY2024", "page": page, "quote": quote}
    return calculate({"operands": [operand], "expression": "x"}, page_texts={1: text, 2: "Other page 9 10"},
                     seen_pages={1, 2}, calculation_id="c1")


@pytest.mark.parametrize("quote, value, unit", [
    ("Accounts payable 2,746.2", "2,746.2", "USD"),                      # the observed pattern: label + the used cell
    ("Accounts payable $ 2,746.2", "2,746.2", "USD"),
    ("Americas 21,648", "21,648", "USD"),                                 # v1.3.0's fuzzy window held 21,856
    ("Discount rate . . . 2.1%", "2.1%", "percent"),                      # dot leaders are not cells
    ("Cost of sales (60.6)", "(60.6)", "USD"),
    ("Capital expenditures, net of construction payable (1,486,843)", "(1,486,843)", "USD"),  # wrapped label, quoted whole
])
def test_valid_row_quotes_are_accepted_with_a_flag(quote, value, unit):
    result = run(quote, value, unit)
    assert result.status == "ok", result.reasons
    assert any("left out" in flag for flag in result.flags)


@pytest.mark.parametrize("quote, value, why", [
    ("Accounts payable 1,642.2", "1,642.2", "a value of another row"),
    ("Accounts payable 2,746.2 2,463.5", "2,746.2", "cells out of order"),
    ("Inventories 1,642", "1,642", "a truncated number"),
    ("Accounts payable ... Inventories 1,642.2", "1,642.2", "an ellipsis over words"),
    ("Sales (60.6)", "(60.6)", "the end of another row's label (Cost of sales)"),
    ("sales restated (2,222.2)", "(2,222.2)", "the continuation of a wrapped label"),
    ("construction payable (1,486,843)", "(1,486,843)", "the continuation of a wrapped label"),
    ("Total 50%", "50%", "a label-less line below the row"),
    ("Net income 200", "200", "a value of the row above"),
    ("Product 800", "800", "a row under a words-only group heading (refused by design: may be a wrapped label)"),
    ("Many columns 9,521", "9,521", "beyond the 16-cell scan limit"),
    ("Capital expenditures, net of construction payable 1,486,843", "1,486,843", "the sign: printed in parentheses"),
])
def test_invalid_or_unverifiable_row_quotes_are_refused(quote, value, why):
    unit = "percent" if value.endswith("%") else "USD"
    assert run(quote, value, unit).status == "refused", why


def test_a_negative_value_needs_its_printed_sign():
    assert run("Accounts payable 2,746.2", "-2,746.2").status == "refused"


def test_a_row_quote_on_another_page_is_refused():
    assert run("Accounts payable 2,746.2", "2,746.2", page=2).status == "refused"


def test_verbatim_and_fuzzy_paths_are_unchanged():
    """C7 runs only where v1.3.0 refused: a verbatim row keeps v1.3.0's checks and adds no flag."""
    result = run("Accounts payable $ 2,463.5 $ 2,746.2", "2,746.2")
    assert result.status == "ok" and not any("left out" in flag for flag in result.flags)


def test_row_alignment_returns_the_page_row():
    assert row_aligned_quote("Inventories 1,642.2", PAGE) == "inventories 1,577.1 1,642.2"
    assert row_aligned_quote("2,746.2", PAGE) is None  # no label
    assert row_aligned_quote("Accounts payable", PAGE) is None  # no cell
