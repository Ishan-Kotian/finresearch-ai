from decimal import Decimal

import pytest

from risk.financial_calculations import (
    finite_decimal,
    safe_ratio,
    calculate_current_ratio,
    calculate_cash_ratio,
    calculate_liabilities_to_assets,
    calculate_equity_to_assets,
    calculate_margin,
    calculate_fcf_margin,
    calculate_growth,
)


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        False,
        "invalid",
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_decimal(value):

    assert finite_decimal(value) is None


@pytest.mark.parametrize(
    "numerator,denominator,expected",
    [
        (30, 100, "0.3"),
        (-20, 100, "-0.2"),
        (0, 100, "0"),
        (150, 100, "1.5"),
    ],
)
def test_safe_ratio(
    numerator,
    denominator,
    expected,
):

    assert safe_ratio(
        numerator,
        denominator,
    ) == Decimal(expected)


@pytest.mark.parametrize(
    "denominator",
    [0, -1, None, float("nan")],
)
def test_invalid_denominator(denominator):

    assert safe_ratio(
        100,
        denominator,
    ) is None


def test_current_ratio():

    assert calculate_current_ratio(
        150, 100
    ) == Decimal("1.5")


def test_cash_ratio():

    assert calculate_cash_ratio(
        40, 100
    ) == Decimal("0.4")


def test_negative_current_assets():

    assert calculate_current_ratio(
        -100, 100
    ) is None


def test_negative_cash():

    assert calculate_cash_ratio(
        -20, 100
    ) is None


def test_liabilities_to_assets():

    assert calculate_liabilities_to_assets(
        60, 100
    ) == Decimal("0.6")


def test_negative_liabilities():

    assert calculate_liabilities_to_assets(
        -10, 100
    ) is None


def test_negative_equity():

    assert calculate_equity_to_assets(
        -20, 100
    ) == Decimal("-0.2")


def test_operating_margin():

    assert calculate_margin(
        25, 100
    ) == Decimal("0.25")


def test_negative_margin():

    assert calculate_margin(
        -25, 100
    ) == Decimal("-0.25")


def test_fcf_margin():

    assert calculate_fcf_margin(
        30, 10, 100
    ) == Decimal("0.2")


def test_negative_fcf_margin():

    assert calculate_fcf_margin(
        10, 30, 100
    ) == Decimal("-0.2")


def test_missing_capex():

    assert calculate_fcf_margin(
        30, None, 100
    ) is None


def test_negative_capex():

    assert calculate_fcf_margin(
        30, -10, 100
    ) is None


@pytest.mark.parametrize(
    "current,previous,expected",
    [
        (120, 100, "0.2"),
        (80, 100, "-0.2"),
        (100, 100, "0"),
        (-20, 100, "-1.2"),
    ],
)
def test_growth(
    current,
    previous,
    expected,
):

    assert calculate_growth(
        current,
        previous,
    ) == Decimal(expected)


@pytest.mark.parametrize(
    "previous",
    [0, -100, None],
)
def test_undefined_growth(previous):

    assert calculate_growth(
        100,
        previous,
    ) is None
