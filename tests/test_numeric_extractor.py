from decimal import Decimal

import pytest

from verification.numeric_extractor import (
    extract_numeric_facts,
    normalize_scaled_value,
)

from verification.numeric_schemas import (
    NumericKind,
)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("$25.8 billion", "25800000000"),
        ("$25,800 million", "25800000000"),
        ("$5 million", "5000000"),
        ("$1.2 trillion", "1200000000000"),
        ("USD 500 thousand", "500000"),
        ("$1.25", "1.25"),
        ("-$5 million", "-5000000"),
    ],
)
def test_money_normalization(text, expected):

    facts = extract_numeric_facts(text)

    assert len(facts) == 1

    assert facts[0].kind == NumericKind.MONEY

    assert facts[0].value == Decimal(expected)


@pytest.mark.parametrize(
    "text,currency",
    [
        ("$5 billion", "USD"),
        ("€5 billion", "EUR"),
        ("£5 billion", "GBP"),
        ("JPY 5 billion", "JPY"),
        ("₹5 billion", "INR"),
    ],
)
def test_currency_extraction(text, currency):

    facts = extract_numeric_facts(text)

    assert facts[0].currency == currency


@pytest.mark.parametrize(
    "text,expected,kind",
    [
        ("14%", "14", NumericKind.PERCENT),
        ("14 percent", "14", NumericKind.PERCENT),
        (
            "150 bps",
            "1.5",
            NumericKind.PERCENTAGE_POINT,
        ),
        (
            "100 basis points",
            "1",
            NumericKind.PERCENTAGE_POINT,
        ),
        (
            "2 percentage points",
            "2",
            NumericKind.PERCENTAGE_POINT,
        ),
    ],
)
def test_percentage_extraction(
    text,
    expected,
    kind,
):

    fact = extract_numeric_facts(text)[0]

    assert fact.value == Decimal(expected)

    assert fact.kind == kind


@pytest.mark.parametrize(
    "text,expected",
    [
        ("FY2025", 2025),
        ("FY25", 2025),
        ("fiscal year 2025", 2025),
        ("fiscal 2024", 2024),
    ],
)
def test_fiscal_year(text, expected):

    fact = extract_numeric_facts(text)[0]

    assert fact.kind == NumericKind.FISCAL_YEAR

    assert fact.value == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Q1", 1),
        ("Q2", 2),
        ("third quarter", 3),
        ("fourth quarter", 4),
    ],
)
def test_quarter(text, expected):

    fact = extract_numeric_facts(text)[0]

    assert fact.kind == NumericKind.QUARTER

    assert fact.value == expected


def test_calendar_year():

    fact = extract_numeric_facts(
        "Revenue in 2024 increased"
    )[0]

    assert fact.kind == NumericKind.YEAR

    assert fact.value == 2024


def test_multiple_facts():

    facts = extract_numeric_facts(
        "Q3 FY2025 revenue was "
        "$25.8 billion, up 14%."
    )

    assert len(facts) == 4


def test_no_numbers():

    assert extract_numeric_facts(
        "Revenue increased substantially."
    ) == []


def test_empty_text():

    assert extract_numeric_facts("") == []


def test_invalid_input():

    with pytest.raises(TypeError):

        extract_numeric_facts(123)


def test_scaled_number():

    assert normalize_scaled_value(
        "25.8",
        "billion",
    ) == Decimal("25800000000")


def test_no_overlapping_facts():

    facts = extract_numeric_facts(
        "$25.8 billion"
    )

    assert len(facts) == 1
