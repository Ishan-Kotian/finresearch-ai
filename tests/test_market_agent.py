from datetime import date

import pytest

from agents.market_schemas import (
    MarketResearchRequest,
)

from agents.nodes.market_analyst import (
    MarketIntelligenceAgent,
)

from agents.market_evidence import (
    format_value,
    render_market_evidence,
)


@pytest.fixture(scope="module")
def agent():

    return MarketIntelligenceAgent()


def request(question, tickers):

    return MarketResearchRequest(
        question=question,
        tickers=tickers,
        as_of=date(2026, 11, 4),
    )


CASES = [
    (
        "Show NVDA historical prices in 2025",
        ["NVDA"],
        "get_market_history",
    ),
    (
        "Calculate AMD volatility in 2024",
        ["AMD"],
        "calculate_market_performance",
    ),
    (
        "Calculate NVDA RSI in 2025",
        ["NVDA"],
        "get_technical_indicators",
    ),
    (
        "Compare NVDA and AMD returns in 2025",
        ["NVDA", "AMD"],
        "compare_market_performance",
    ),
    (
        "Calculate NVDA and AMD correlation in 2025",
        ["NVDA", "AMD"],
        "calculate_correlation_matrix",
    ),
    (
        "Analyze NVDA and AMD portfolio risk in 2025",
        ["NVDA", "AMD"],
        "analyze_portfolio_risk",
    ),
    (
        "Calculate NVDA beta against MSFT in 2025",
        ["NVDA", "MSFT"],
        "calculate_relative_performance",
    ),
]


@pytest.mark.parametrize(
    "question,tickers,tool",
    CASES,
)
def test_market_agent_execution(
    agent,
    question,
    tickers,
    tool,
):

    result = agent.research(
        request(question, tickers)
    )

    assert result.status.value in {
        "success", "partial"
    }, result.warnings

    assert result.selected_tool == tool

    assert result.execution is not None

    assert result.execution.data

    assert result.answer

    assert result.telemetry.model_calls == 0

    assert result.telemetry.executed_calls == 1


@pytest.mark.parametrize(
    "question,tickers,tool",
    CASES,
)
def test_market_agent_cutoff(
    agent,
    question,
    tickers,
    tool,
):

    result = agent.research(
        request(question, tickers)
    )

    assert result.status.value in {
        "success", "partial"
    }

    assert result.arguments["as_of"] == "2026-11-04"

    assert (
        result.execution.data["request"]["as_of"]
        == "2026-11-04"
    )


def test_unauthorized_company(agent):

    result = agent.research(
        request(
            "Calculate AAPL returns in 2025",
            ["NVDA"],
        )
    )

    assert result.status.value == "blocked"

    assert result.telemetry.executed_calls == 0


def test_missing_company(agent):

    result = agent.research(
        request(
            "Calculate returns in 2025",
            [],
        )
    )

    assert (
        result.status.value
        == "clarification_required"
    )


def test_inferred_company(agent):

    result = agent.research(
        request(
            "Calculate NVDA returns in 2025",
            [],
        )
    )

    assert result.status.value in {
        "success", "partial"
    }

    assert result.tickers == ["NVDA"]


@pytest.mark.parametrize(
    "question",
    [
        "Calculate NVDA returns in 2027",
        "Calculate NVDA returns",
        "Predict NVDA returns in 2025",
        "Calculate NVDA beta in 2025",
        "Calculate NVDA live prices in 2025",
    ],
)
def test_unresolved_request(agent, question):

    result = agent.research(
        request(question, ["NVDA"])
    )

    assert (
        result.status.value
        == "clarification_required"
    )

    assert result.telemetry.executed_calls == 0


def test_market_source_metadata(agent):

    result = agent.research(
        request(
            "Calculate NVDA returns in 2025",
            ["NVDA"],
        )
    )

    assert result.sources

    assert (
        result.sources[0]["source_type"]
        == "local_market_dataset"
    )

    assert not result.sources[0][
        "independently_verified"
    ]


def test_percentage_formatting():

    assert format_value(
        "cumulative_return", 0.25
    ) == "25.00%"


def test_missing_metric_formatting():

    assert format_value(
        "cagr", None
    ) == "Unavailable"


def test_negative_return_formatting():

    assert format_value(
        "cumulative_return", -0.15
    ) == "-15.00%"


def test_report_contains_limitations():

    report = render_market_evidence(
        "calculate_market_performance",
        {
            "request": {
                "ticker": "NVDA",
                "start_date": "2025-01-01",
                "end_date": "2025-12-31",
                "as_of": "2026-11-04",
                "price_type": "adj_close",
            },
            "metrics": {
                "cumulative_return": 0.25,
            },
        },
        ["Historical data only"],
    )

    assert "25.00%" in report

    assert "Historical data only" in report


def test_session_isolation(agent):

    query = request(
        "Calculate NVDA returns in 2025",
        ["NVDA"],
    )

    first = agent.research(query)

    second = agent.research(query)

    assert first.status.value in {
        "success", "partial"
    }

    assert second.status.value in {
        "success", "partial"
    }

    assert first.request_id != second.request_id

    assert second.telemetry.duplicate_calls == 0
