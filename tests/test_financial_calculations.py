from decimal import Decimal

import pytest

from financial.calculations import (
    to_decimal,
    safe_divide,
    percentage_ratio,
    year_over_year_growth,
    gross_margin,
    operating_margin,
    net_profit_margin,
    free_cash_flow,
    current_ratio,
    average_balance,
    return_on_assets,
    return_on_equity,
    research_intensity,
)


def test_decimal_conversion():

    assert to_decimal(0.1) == Decimal("0.1")


def test_invalid_number():

    with pytest.raises(ValueError):
        to_decimal("invalid")


def test_nan_rejected():

    with pytest.raises(ValueError):
        to_decimal(float("nan"))


def test_infinity_rejected():

    with pytest.raises(ValueError):
        to_decimal(float("inf"))


def test_boolean_rejected():

    with pytest.raises(ValueError):
        to_decimal(True)


def test_safe_divide():

    assert safe_divide(10, 2) == Decimal("5")


def test_zero_denominator():

    assert safe_divide(10, 0) is None


def test_percentage_ratio():

    assert percentage_ratio(25, 100) == Decimal("25")


def test_positive_growth():

    assert year_over_year_growth(
        130, 100
    ) == Decimal("30")


def test_negative_growth():

    assert year_over_year_growth(
        80, 100
    ) == Decimal("-20")


def test_zero_previous_period():

    assert year_over_year_growth(100, 0) is None


def test_negative_previous_period():

    assert year_over_year_growth(100, -50) is None


def test_gross_margin():

    assert gross_margin(60, 100) == Decimal("60")


def test_operating_margin():

    assert operating_margin(30, 100) == Decimal("30")


def test_net_margin():

    assert net_profit_margin(20, 100) == Decimal("20")


def test_free_cash_flow():

    assert free_cash_flow(50, 10) == Decimal("40")


def test_negative_free_cash_flow():

    assert free_cash_flow(10, 20) == Decimal("-10")


def test_negative_capex_rejected():

    with pytest.raises(ValueError):
        free_cash_flow(50, -10)


def test_current_ratio():

    assert current_ratio(150, 100) == Decimal("1.5")


def test_average_balance():

    assert average_balance(100, 200) == Decimal("150")


def test_return_on_assets():

    assert return_on_assets(
        15, 100, 200
    ) == Decimal("10")


def test_return_on_equity():

    assert return_on_equity(
        20, 80, 120
    ) == Decimal("20")


def test_negative_equity():

    assert return_on_equity(20, -80, -120) is None


def test_research_intensity():

    assert research_intensity(10, 100) == Decimal("10")


def test_decimal_precision():

    assert free_cash_flow(
        "0.3", "0.1"
    ) == Decimal("0.2")
