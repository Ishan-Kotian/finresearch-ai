import pytest

from types import SimpleNamespace

from agents.financial_intent import (
    FinancialIntentRouter,
)

from agents.tools.selector import (
    DynamicFinancialToolSelector,
)


@pytest.mark.parametrize(
    "question,expected",
    [

        (
            "Compare NVIDIA and Microsoft FY2025 revenue",
            "compare_companies",
        ),

        (
            "Calculate Apple FY2025 annual revenue growth",
            "calculate_annual_growth",
        ),

        (
            "Calculate AMD FY2025 Q3 year-over-year revenue growth",
            "calculate_quarterly_growth",
        ),

        (
            "Calculate AMD FY2025 Q3 YoY revenue growth",
            "calculate_quarterly_growth",
        ),

        (
            "Calculate AMD FY2025 Q3 QoQ revenue growth",
            "calculate_quarterly_growth",
        ),

        (
            "Retrieve AMD FY2025 quarterly revenue",
            "get_quarterly_financials",
        ),

        (
            "Retrieve Microsoft's FY2025 financial statement",
            "get_financial_statement",
        ),

        (
            "Calculate NVIDIA TTM revenue ending FY2025 Q4",
            "calculate_ttm",
        ),

        (
            "Calculate NVIDIA trailing twelve-month revenue",
            "calculate_ttm",
        ),

        (
            "Reconcile Alphabet annual revenue against quarterly revenue",
            "reconcile_financials",
        ),

        (
            "Retrieve NVIDIA revenue from 2024-01-29 through 2025-01-26",
            "get_financial_metric",
        ),

        (
            "Compare Apple and Microsoft FY2025 operating margin",
            "compare_companies",
        ),
    ],
)
def test_intent_routing(question, expected):

    result = FinancialIntentRouter().route(
        question
    )

    assert expected in result.selected_tools


def test_fiscal_year_extraction():

    result = FinancialIntentRouter().route(
        "Compare FY2024 and FY2025 revenue"
    )

    assert result.fiscal_years == [
        2024,
        2025,
    ]


def test_quarter_extraction():

    result = FinancialIntentRouter().route(
        "Calculate FY2025 Q3 revenue growth"
    )

    assert result.quarters == [3]


def test_unknown_intent():

    result = FinancialIntentRouter().route(
        "Tell me about NVIDIA"
    )

    assert result.selected_tools == []

    assert result.confidence == "low"


def test_complex_comparison_fallback():

    result = FinancialIntentRouter().route(
        "Compare AMD and NVIDIA quarterly revenue growth"
    )

    assert result.selected_tools == []


def test_ttm_not_quarterly_financials():

    result = FinancialIntentRouter().route(
        "Calculate NVIDIA TTM revenue ending FY2025 Q4"
    )

    assert result.selected_tools == [
        "calculate_ttm"
    ]


def test_reconciliation_not_quarterly_financials():

    result = FinancialIntentRouter().route(
        "Reconcile annual revenue with quarterly revenue"
    )

    assert result.selected_tools == [
        "reconcile_financials"
    ]


def test_dynamic_tool_selection():

    tools = [

        SimpleNamespace(
            name="compare_companies"
        ),

        SimpleNamespace(
            name="calculate_quarterly_growth"
        ),
    ]

    selector = DynamicFinancialToolSelector(
        tools
    )

    selected, plan = selector.select(
        "Compare Apple and Microsoft FY2025 revenue"
    )

    assert len(selected) == 1

    assert selected[0].name == (
        "compare_companies"
    )


def test_dynamic_selector_fallback():

    tools = [

        SimpleNamespace(
            name="compare_companies"
        ),

        SimpleNamespace(
            name="calculate_quarterly_growth"
        ),
    ]

    selected, plan = (
        DynamicFinancialToolSelector(tools)
        .select("Analyze NVIDIA")
    )

    assert len(selected) == 2


def test_missing_registered_tool():

    tools = [

        SimpleNamespace(
            name="compare_companies"
        ),
    ]

    selected, plan = (
        DynamicFinancialToolSelector(tools)
        .select("Calculate AMD FY2025 Q3 YoY growth")
    )

    assert len(selected) == 1

    assert plan.warnings
