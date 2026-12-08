from decimal import Decimal

import pytest

from competitor.financial_calculations import (
    finite_decimal,
    safe_ratio,
    growth,
    calculate_metric,
)

from competitor.metric_registry import (
    COMPETITOR_METRICS,
)


@pytest.mark.parametrize(
    "name,current,prior,expected",
    [
        ("revenue", {"revenue": 100}, {}, "100"),

        (
            "operating_income",
            {"operating_income": 30},
            {},
            "30",
        ),

        (
            "net_income",
            {"net_income": -10},
            {},
            "-10",
        ),

        (
            "gross_margin",
            {"gross_profit": 60, "revenue": 100},
            {},
            "0.6",
        ),

        (
            "operating_margin",
            {"operating_income": 30, "revenue": 100},
            {},
            "0.3",
        ),

        (
            "net_profit_margin",
            {"net_income": 20, "revenue": 100},
            {},
            "0.2",
        ),

        (
            "revenue_growth",
            {"revenue": 100},
            {"revenue": 80},
            "0.25",
        ),

        (
            "net_income_growth",
            {"net_income": 30},
            {"net_income": 20},
            "0.5",
        ),

        (
            "rd_intensity",
            {"rd_expense": 15, "revenue": 100},
            {},
            "0.15",
        ),

        (
            "operating_cash_flow_margin",
            {"operating_cash_flow": 40, "revenue": 100},
            {},
            "0.4",
        ),

        (
            "free_cash_flow",
            {
                "operating_cash_flow": 40,
                "capital_expenditure": 10,
            },
            {},
            "30",
        ),

        (
            "free_cash_flow_margin",
            {
                "operating_cash_flow": 40,
                "capital_expenditure": 10,
                "revenue": 100,
            },
            {},
            "0.3",
        ),

        (
            "liabilities_to_assets",
            {
                "total_liabilities": 50,
                "total_assets": 200,
            },
            {},
            "0.25",
        ),

        (
            "cash_to_assets",
            {
                "cash_equivalents": 20,
                "total_assets": 200,
            },
            {},
            "0.1",
        ),

        (
            "return_on_assets",
            {"net_income": 20, "total_assets": 120},
            {"total_assets": 80},
            "0.2",
        ),
    ],
)
def test_financial_metrics(
    name,
    current,
    prior,
    expected,
):

    assert calculate_metric(
        name,
        current,
        prior,
    ) == Decimal(expected)


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        False,
        float("nan"),
        float("inf"),
        "-Infinity",
        "invalid",
    ],
)
def test_invalid_decimal(value):

    assert finite_decimal(value) is None


@pytest.mark.parametrize(
    "denominator",
    [0, -1, None, float("nan")],
)
def test_invalid_denominator(denominator):

    assert safe_ratio(
        100,
        denominator,
    ) is None


@pytest.mark.parametrize(
    "previous",
    [0, -10, None],
)
def test_invalid_growth_baseline(previous):

    assert growth(100, previous) is None


def test_negative_operating_margin():

    assert calculate_metric(
        "operating_margin",
        {
            "operating_income": -20,
            "revenue": 100,
        },
    ) == Decimal("-0.2")


def test_negative_free_cash_flow():

    assert calculate_metric(
        "free_cash_flow",
        {
            "operating_cash_flow": 10,
            "capital_expenditure": 30,
        },
    ) == Decimal("-20")


def test_invalid_capex():

    assert calculate_metric(
        "free_cash_flow",
        {
            "operating_cash_flow": 10,
            "capital_expenditure": -30,
        },
    ) is None


def test_missing_input():

    assert calculate_metric(
        "gross_margin",
        {"revenue": 100},
    ) is None


def test_registry_count():

    assert len(COMPETITOR_METRICS) == 15
