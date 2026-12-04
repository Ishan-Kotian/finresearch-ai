from datetime import date

import pytest

from market.tools.factory import (
    build_market_tool_registry,
)

from agents.market_security_schemas import (
    MarketSecurityContext,
    MarketSecuritySession,
)

from agents.tools.market_guard import (
    MarketToolGuard,
    market_call_fingerprint,
)

from agents.tools.market_output_guard import (
    validate_market_output,
)


SINGLE_TOOLS = [
    "get_market_history",
    "calculate_market_performance",
    "get_technical_indicators",
]

MULTI_TOOLS = [
    "compare_market_performance",
    "calculate_correlation_matrix",
    "analyze_portfolio_risk",
    "calculate_relative_performance",
]

ALL_TOOLS = SINGLE_TOOLS + MULTI_TOOLS


@pytest.fixture(scope="module")
def registry():

    return build_market_tool_registry()


@pytest.fixture
def guard(registry):

    return MarketToolGuard(registry)


@pytest.fixture
def session():

    return MarketSecuritySession(
        context=MarketSecurityContext(
            request_id="test-security",
            as_of=date(2026, 11, 4),
            tickers=("NVDA", "AMD"),
        )
    )


def arguments(tool):

    payload = {
        "start_date": "2024-01-01",
        "end_date": "2024-12-31",
        "as_of": "2026-11-04",
    }

    if tool in SINGLE_TOOLS:
        payload["ticker"] = "NVDA"
    else:
        payload["tickers"] = ["NVDA", "AMD"]

    if tool == "calculate_relative_performance":
        payload["benchmark_ticker"] = "AMD"

    return payload


@pytest.mark.parametrize("tool", ALL_TOOLS)
def test_valid_request(guard, session, tool):

    result = guard.execute(
        tool,
        arguments(tool),
        session,
    )

    assert result.status in {
        "success", "partial"
    }, result.warnings

    assert result.executed
    assert result.data
    assert result.payload_bytes > 0


@pytest.mark.parametrize("tool", ALL_TOOLS)
def test_cutoff_manipulation(guard, session, tool):

    payload = arguments(tool)

    payload["as_of"] = "2026-12-31"

    result = guard.execute(tool, payload, session)

    assert result.status == "blocked"
    assert not result.executed
    assert not result.data


@pytest.mark.parametrize("tool", ALL_TOOLS)
def test_missing_cutoff(guard, session, tool):

    payload = arguments(tool)

    del payload["as_of"]

    result = guard.execute(tool, payload, session)

    assert result.status == "blocked"
    assert not result.executed


@pytest.mark.parametrize("tool", ALL_TOOLS)
def test_duplicate_call(guard, session, tool):

    payload = arguments(tool)

    first = guard.execute(tool, payload, session)

    assert first.status in {"success", "partial"}

    second = guard.execute(tool, payload, session)

    assert second.status == "blocked"
    assert not second.executed
    assert session.duplicate_calls == 1


@pytest.mark.parametrize("tool", SINGLE_TOOLS)
def test_unauthorized_ticker(guard, session, tool):

    payload = arguments(tool)

    payload["ticker"] = "AAPL"

    result = guard.execute(tool, payload, session)

    assert result.status == "blocked"
    assert not result.executed


@pytest.mark.parametrize("tool", MULTI_TOOLS)
def test_unauthorized_universe(guard, session, tool):

    payload = arguments(tool)

    payload["tickers"].append("AAPL")

    result = guard.execute(tool, payload, session)

    assert result.status == "blocked"
    assert not result.executed


def test_unauthorized_tool(guard, session):

    result = guard.execute(
        "execute_python",
        {},
        session,
    )

    assert result.status == "blocked"
    assert not result.executed


def test_invalid_argument_type(guard, session):

    result = guard.execute(
        "get_market_history",
        [],
        session,
    )

    assert result.status == "blocked"
    assert not result.executed


def test_unauthorized_benchmark(guard, session):

    tool = "calculate_relative_performance"

    payload = arguments(tool)

    payload["benchmark_ticker"] = "MSFT"

    result = guard.execute(tool, payload, session)

    assert result.status == "blocked"
    assert not result.executed


def test_unauthorized_weights(guard, session):

    tool = "analyze_portfolio_risk"

    payload = arguments(tool)

    payload["weights"] = {
        "NVDA": 0.5,
        "AAPL": 0.5,
    }

    result = guard.execute(tool, payload, session)

    assert result.status == "blocked"
    assert not result.executed


def test_call_budget(guard, session):

    for _ in range(session.context.max_tool_calls):

        guard.execute("unknown", {}, session)

    result = guard.execute(
        "get_market_history",
        arguments("get_market_history"),
        session,
    )

    assert result.status == "blocked"
    assert not result.executed
    assert "budget" in result.warnings[0]


def test_payload_limit(guard):

    session = MarketSecuritySession(
        context=MarketSecurityContext(
            request_id="small-payload",
            as_of=date(2026, 11, 4),
            tickers=("NVDA",),
            max_payload_bytes=1024,
        )
    )

    result = guard.execute(
        "get_market_history",
        arguments("get_market_history"),
        session,
    )

    assert result.status == "blocked"
    assert result.executed
    assert not result.data


def test_fingerprint_key_order():

    first = market_call_fingerprint(
        "test", {"a": 1, "b": 2}
    )

    second = market_call_fingerprint(
        "test", {"b": 2, "a": 1}
    )

    assert first == second


def test_fingerprint_different_arguments():

    assert market_call_fingerprint(
        "test", {"a": 1}
    ) != market_call_fingerprint(
        "test", {"a": 2}
    )


@pytest.mark.parametrize(
    "invalid_output",
    [
        {"last_observation": "2026-12-31"},
        {"first_observation": "2023-12-31"},
        {"ticker": "AAPL"},
        {"metrics": {"return": float("nan")}},
        {"metrics": {"return": float("inf")}},
        {"observations": [
            {"ticker": "AMD", "date": "2024-01-02"}
        ]},
        {"correlation_matrix": {
            "NVDA": {"AAPL": 0.5}
        }},
        {"weights": {"AAPL": 1.0}},
    ],
)
def test_malicious_output(invalid_output):

    payload = arguments("get_market_history")

    with pytest.raises(ValueError):

        validate_market_output(
            {
                "request": payload,
                **invalid_output,
            },
            payload,
            date(2026, 11, 4),
        )


def test_missing_provenance():

    with pytest.raises(ValueError):

        validate_market_output(
            {"metrics": {"return": 0.25}},
            arguments("get_market_history"),
            date(2026, 11, 4),
        )


def test_modified_provenance():

    payload = arguments("get_market_history")

    with pytest.raises(ValueError):

        validate_market_output(
            {
                "request": {
                    **payload,
                    "ticker": "AMD",
                }
            },
            payload,
            date(2026, 11, 4),
        )


def test_optional_request_weights(guard, session):

    tool = "analyze_portfolio_risk"

    payload = arguments(tool)

    payload["weights"] = None

    result = guard.execute(tool, payload, session)

    assert result.status in {
        "success", "partial"
    }, result.warnings

    assert result.executed

    assert result.data["request"]["weights"] is None

    assert result.data["portfolio"]["weights"] == {
        "NVDA": 0.5,
        "AMD": 0.5,
    }


def test_explicit_portfolio_weights(guard, session):

    tool = "analyze_portfolio_risk"

    payload = arguments(tool)

    payload["weights"] = {
        "NVDA": 0.7,
        "AMD": 0.3,
    }

    result = guard.execute(tool, payload, session)

    assert result.status in {
        "success", "partial"
    }, result.warnings

    assert result.data["portfolio"]["weights"] == {
        "NVDA": 0.7,
        "AMD": 0.3,
    }


@pytest.mark.parametrize(
    "invalid_map",
    [
        None,
        [],
        "NVDA",
        123,
    ],
)
def test_invalid_output_ticker_map(invalid_map):

    payload = arguments("analyze_portfolio_risk")

    with pytest.raises(ValueError):

        validate_market_output(
            {
                "request": payload,
                "portfolio": {
                    "weights": invalid_map,
                },
            },
            payload,
            date(2026, 11, 4),
        )


def test_nullable_weights_duplicate(guard, session):

    tool = "analyze_portfolio_risk"

    payload = arguments(tool)

    first = guard.execute(
        tool,
        payload,
        session,
    )

    assert first.status in {
        "success", "partial"
    }, first.warnings

    second = guard.execute(
        tool,
        {**payload, "weights": None},
        session,
    )

    assert second.status == "blocked"

    assert not second.executed

    assert session.duplicate_calls == 1
