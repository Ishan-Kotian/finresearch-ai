from datetime import date

import pytest

from market.tools.factory import (
    build_market_tool_registry,
)

from agents.market_security_schemas import (
    MarketSecurityContext,
    MarketSecuritySession,
)

from agents.market_argument_resolver import (
    MarketArgumentResolver,
)

from agents.tools.market_guard import MarketToolGuard


@pytest.fixture(scope="module")
def registry():

    return build_market_tool_registry()


@pytest.fixture
def resolver(registry):

    return MarketArgumentResolver(registry)


@pytest.fixture
def context():

    return MarketSecurityContext(
        request_id="resolver-test",
        as_of=date(2026, 11, 4),
        tickers=("NVDA", "AMD", "MSFT"),
    )


VALID_CASES = [
    (
        "Show NVDA historical prices in 2025",
        "get_market_history",
    ),
    (
        "Calculate AMD volatility in 2024",
        "calculate_market_performance",
    ),
    (
        "Calculate NVDA RSI in 2025",
        "get_technical_indicators",
    ),
    (
        "Compare NVDA and AMD returns in 2025",
        "compare_market_performance",
    ),
    (
        "Calculate NVDA and AMD correlation in 2025",
        "calculate_correlation_matrix",
    ),
    (
        "Analyze NVDA and AMD portfolio risk in 2025",
        "analyze_portfolio_risk",
    ),
    (
        "Calculate NVDA beta against MSFT in 2025",
        "calculate_relative_performance",
    ),
]


@pytest.mark.parametrize(
    "question,expected_tool",
    VALID_CASES,
)
def test_correct_tool(
    resolver,
    context,
    question,
    expected_tool,
):

    result = resolver.resolve(
        question,
        context,
    )

    assert result.resolved, result.warnings

    assert result.tool_name == expected_tool

    assert result.arguments["as_of"] == "2026-11-04"


@pytest.mark.parametrize(
    "question,expected_tool",
    VALID_CASES,
)
def test_guarded_execution(
    resolver,
    registry,
    context,
    question,
    expected_tool,
):

    resolved = resolver.resolve(
        question,
        context,
    )

    assert resolved.resolved, resolved.warnings

    guard = MarketToolGuard(registry)

    session = MarketSecuritySession(
        context=context
    )

    result = guard.execute(
        resolved.tool_name,
        resolved.arguments,
        session,
    )

    assert result.status in {
        "success", "partial"
    }, result.warnings

    assert result.executed


@pytest.mark.parametrize(
    "question",
    [
        "Calculate AAPL returns in 2025",
        "Calculate NVDA returns in 2027",
        "Calculate NVDA returns",
        "Calculate NVDA and AMD volatility in 2025",
        "Calculate NVDA beta in 2025",
        "Calculate NVDA beta against AAPL in 2025",
        "Calculate NVDA returns in 2024 and 2025",
        "Calculate NVDA returns from 2025-01-01",
        "Calculate NVDA returns from 2026-01-01 to 2027-01-01",
        "Calculate NVDA RSI and correlation in 2025",
        "Calculate NVDA returns and also show RSI in 2025",
        "Analyze NVDA and AMD portfolio weights in 2025",
        "Calculate NVDA returns in fiscal 2025",
        "Predict NVDA returns in 2025",
        "Calculate NVDA live prices in 2025",
        "Calculate NVDA returns as of 2025",
    ],
)
def test_unresolved_requests(
    resolver,
    context,
    question,
):

    result = resolver.resolve(
        question,
        context,
    )

    assert not result.resolved

    assert not result.arguments

    assert result.warnings


@pytest.mark.parametrize(
    "question,start,end",
    [
        (
            "Calculate NVDA returns in 2025",
            "2025-01-01",
            "2025-12-31",
        ),
        (
            "Calculate NVDA returns in 2026 YTD",
            "2026-01-01",
            "2026-11-04",
        ),
        (
            "Calculate NVDA returns in last 30 days",
            "2026-10-06",
            "2026-11-04",
        ),
        (
            "Calculate NVDA returns in last 90 days",
            "2026-08-07",
            "2026-11-04",
        ),
        (
            "Calculate NVDA returns from "
            "2024-03-01 to 2024-09-30",
            "2024-03-01",
            "2024-09-30",
        ),
    ],
)
def test_temporal_resolution(
    resolver,
    context,
    question,
    start,
    end,
):

    result = resolver.resolve(
        question,
        context,
    )

    assert result.resolved, result.warnings

    assert result.arguments["start_date"] == start

    assert result.arguments["end_date"] == end

    assert result.arguments["as_of"] == "2026-11-04"


def test_explicit_benchmark(resolver, context):

    result = resolver.resolve(
        "Calculate NVDA beta against MSFT in 2025",
        context,
    )

    assert result.resolved

    assert result.arguments["benchmark_ticker"] == "MSFT"


def test_raw_price_basis(resolver, context):

    result = resolver.resolve(
        "Calculate NVDA returns using raw close in 2025",
        context,
    )

    assert result.resolved

    assert result.arguments["price_type"] == "close"


def test_default_adjusted_price(resolver, context):

    result = resolver.resolve(
        "Calculate NVDA returns in 2025",
        context,
    )

    assert result.resolved

    assert result.arguments["price_type"] == "adj_close"


def test_company_alias(resolver, context):

    result = resolver.resolve(
        "Calculate Nvidia returns in 2025",
        context,
    )

    assert result.resolved

    assert result.arguments["ticker"] == "NVDA"
