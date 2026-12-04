import pytest

from agents.argument_resolver import (
    FinancialArgumentResolver,
    extract_metrics,
    extract_comparison,
)

from agents.schemas import AgentResearchRequest

from financial.tools.registry import (
    FinancialToolRegistry,
)


@pytest.fixture(scope="module")
def resolver():

    return FinancialArgumentResolver(
        FinancialToolRegistry()
    )


def request(question, tickers):

    return AgentResearchRequest(

        question=question,

        tickers=tickers,

        as_of="2026-11-04",
    )


@pytest.mark.parametrize(
    "question,tickers,tool",
    [

        (
            "Compare NVIDIA and Microsoft FY2025 revenue",
            ["NVDA", "MSFT"],
            "compare_companies",
        ),

        (
            "Calculate Apple FY2025 annual revenue growth",
            ["AAPL"],
            "calculate_annual_growth",
        ),

        (
            "Retrieve Microsoft FY2025 financial statement",
            ["MSFT"],
            "get_financial_statement",
        ),

        (
            "Retrieve AMD FY2025 quarterly revenue",
            ["AMD"],
            "get_quarterly_financials",
        ),

        (
            "Calculate AMD FY2025 Q3 year-over-year revenue growth",
            ["AMD"],
            "calculate_quarterly_growth",
        ),

        (
            "Calculate NVIDIA TTM revenue ending FY2025 Q4",
            ["NVDA"],
            "calculate_ttm",
        ),

        (
            "Reconcile Alphabet FY2025 annual revenue against quarterly revenue",
            ["GOOGL"],
            "reconcile_financials",
        ),

        (
            "Retrieve NVIDIA revenue from 2024-01-29 through 2025-01-26",
            ["NVDA"],
            "get_financial_metric",
        ),

        (
            "Compare Apple and Microsoft FY2025 operating margin",
            ["AAPL", "MSFT"],
            "compare_companies",
        ),

        (
            "Calculate Alphabet FY2025 Q3 YoY revenue growth",
            ["GOOGL"],
            "calculate_quarterly_growth",
        ),
    ],
)
def test_resolved_tool(
    resolver,
    question,
    tickers,
    tool,
):

    result = resolver.resolve(
        request(question, tickers)
    )

    assert result.resolved, result.warnings

    assert result.tool_name == tool

    assert result.arguments["as_of"] == (
        "2026-11-04"
    )


@pytest.mark.parametrize(
    "text,expected",
    [
        ("year-over-year growth", "yoy"),
        ("YoY growth", "yoy"),
        ("quarter-over-quarter growth", "qoq"),
        ("QoQ growth", "qoq"),
        ("growth", None),
        ("YoY and QoQ growth", None),
    ],
)
def test_comparison_normalization(
    text,
    expected,
):

    assert extract_comparison(text) == expected


def test_multiple_metrics():

    assert len(
        extract_metrics("revenue and net income")
    ) == 2


def test_ambiguous_metric(resolver):

    result = resolver.resolve(

        request(
            "Compare NVIDIA and AMD FY2025 revenue and net income",
            ["NVDA", "AMD"],
        )
    )

    assert not result.resolved


def test_multiple_fiscal_years(resolver):

    result = resolver.resolve(

        request(
            "Compare NVIDIA and AMD FY2024 and FY2025 revenue",
            ["NVDA", "AMD"],
        )
    )

    assert not result.resolved


def test_missing_quarter(resolver):

    result = resolver.resolve(

        request(
            "Calculate AMD FY2025 quarterly YoY revenue growth",
            ["AMD"],
        )
    )

    assert not result.resolved


def test_conflicting_scope(resolver):

    result = resolver.resolve(

        request(
            "Calculate Apple FY2025 annual revenue growth",
            ["NVDA"],
        )
    )

    assert not result.resolved


def test_future_period(resolver):

    result = resolver.resolve(

        request(
            "Retrieve NVIDIA revenue from 2027-01-01 through 2027-12-31",
            ["NVDA"],
        )
    )

    assert not result.resolved


def test_reversed_period(resolver):

    result = resolver.resolve(

        request(
            "Retrieve NVIDIA revenue from 2025-01-26 through 2024-01-29",
            ["NVDA"],
        )
    )

    assert not result.resolved


def test_unknown_question(resolver):

    result = resolver.resolve(

        request(
            "Tell me about NVIDIA",
            ["NVDA"],
        )
    )

    assert not result.resolved


def test_compound_question(resolver):

    result = resolver.resolve(

        request(
            "Compare NVIDIA and AMD FY2025 revenue and also explain their risks",
            ["NVDA", "AMD"],
        )
    )

    assert not result.resolved
