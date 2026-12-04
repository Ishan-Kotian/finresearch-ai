import json

import numpy as np
import pytest

from decimal import Decimal

from market.tools.factory import build_market_tool_registry

from market.tools.serialization import normalize_json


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


def arguments(tool):

    payload = {
        "start_date": "2024-01-01",
        "end_date": "2024-12-31",
        "as_of": "2026-11-04",
        "price_type": "adj_close",
    }

    if tool in SINGLE_TOOLS:

        payload["ticker"] = "NVDA"

    else:

        payload["tickers"] = ["NVDA", "AMD"]

    if tool == "calculate_relative_performance":

        payload["benchmark_ticker"] = "AMD"

    return payload


def test_all_tools_registered(registry):

    assert set(registry.tools) == set(ALL_TOOLS)


@pytest.mark.parametrize("tool", ALL_TOOLS)
def test_tool_execution(registry, tool):

    result = registry.execute(
        tool,
        arguments(tool),
    )

    assert result.status.value in {
        "success",
        "partial",
    }, result.warnings

    assert result.data

    assert result.tool_name == tool


@pytest.mark.parametrize("tool", ALL_TOOLS)
def test_json_serialization(registry, tool):

    result = registry.execute(
        tool,
        arguments(tool),
    )

    assert result.status.value in {
        "success",
        "partial",
    }

    json.dumps(
        result.model_dump(mode="json"),
        allow_nan=False,
    )


@pytest.mark.parametrize("tool", ALL_TOOLS)
def test_future_end_date_blocked(registry, tool):

    payload = arguments(tool)

    payload["end_date"] = "2026-12-31"

    result = registry.execute(tool, payload)

    assert result.status.value == "blocked"

    assert not result.data


@pytest.mark.parametrize("tool", ALL_TOOLS)
def test_unknown_argument_blocked(registry, tool):

    payload = arguments(tool)

    payload["override_validation"] = True

    result = registry.execute(tool, payload)

    assert result.status.value == "blocked"


@pytest.mark.parametrize("tool", SINGLE_TOOLS)
def test_unknown_ticker_blocked(registry, tool):

    payload = arguments(tool)

    payload["ticker"] = "UNKNOWN"

    result = registry.execute(tool, payload)

    assert result.status.value == "blocked"


def test_relative_requires_benchmark(registry):

    tool = "calculate_relative_performance"

    payload = arguments(tool)

    del payload["benchmark_ticker"]

    result = registry.execute(tool, payload)

    assert result.status.value == "blocked"


def test_benchmark_outside_scope(registry):

    tool = "calculate_relative_performance"

    payload = arguments(tool)

    payload["benchmark_ticker"] = "AAPL"

    result = registry.execute(tool, payload)

    assert result.status.value == "blocked"


def test_correlation_projection(registry):

    tool = "calculate_correlation_matrix"

    result = registry.execute(tool, arguments(tool))

    assert result.data["correlation_matrix"]

    assert result.data["covariance_matrix"]

    assert "portfolio" not in result.data

    assert "company_statistics" not in result.data


def test_portfolio_projection(registry):

    tool = "analyze_portfolio_risk"

    result = registry.execute(tool, arguments(tool))

    assert result.data["portfolio"] is not None

    assert "correlation_matrix" not in result.data


def test_comparison_projection(registry):

    tool = "compare_market_performance"

    result = registry.execute(tool, arguments(tool))

    assert len(result.data["company_statistics"]) == 2

    assert "portfolio" not in result.data


def test_relative_projection(registry):

    tool = "calculate_relative_performance"

    result = registry.execute(tool, arguments(tool))

    for row in result.data["company_statistics"]:

        assert "beta" in row

        assert "tracking_error" in row

        assert "cumulative_return" not in row


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        Decimal("NaN"),
        np.float64("inf"),
    ],
)
def test_nonfinite_values_rejected(value):

    with pytest.raises(ValueError):

        normalize_json({"metric": value})


def test_unsupported_object_rejected():

    with pytest.raises(TypeError):

        normalize_json(object())


def test_numpy_scalar_serialization():

    assert normalize_json(np.int64(100)) == 100

    assert normalize_json(np.float64(0.25)) == 0.25
