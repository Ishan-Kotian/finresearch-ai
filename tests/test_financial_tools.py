import pytest

from financial.tools.registry import (
    FinancialToolRegistry,
)

from financial.tools.schemas import (
    FinancialToolResult,
    ToolStatus,
)

from financial.tools.integrity import (
    FinancialIntegrityService,
)

from financial.reconciliation_schemas import (
    ReconciliationStatus,
)

from types import SimpleNamespace


class FakeHandlers:

    def __getattr__(self, name):

        def handler(request):

            return FinancialToolResult(

                tool_name=name,

                status=ToolStatus.SUCCESS,

                data=request.model_dump(
                    mode="json"
                ),
            )

        return handler


@pytest.fixture
def registry():

    return FinancialToolRegistry(
        handlers=FakeHandlers()
    )


def valid_arguments():

    return {

        "ticker": "AAPL",

        "metric": "revenue",

        "fiscal_year": 2025,

        "as_of": "2026-11-04",
    }


def test_eight_registered_tools(registry):

    assert len(registry.list_tools()) == 8


def test_unique_tool_names(registry):

    names = [

        tool["name"]

        for tool in registry.list_tools()
    ]

    assert len(names) == len(set(names))


def test_json_schema_available(registry):

    for tool in registry.list_tools():

        assert "properties" in tool["parameters"]


def test_unknown_tool(registry):

    result = registry.execute(
        "execute_sql",
        {},
    )

    assert result.status == ToolStatus.ERROR


def test_valid_execution(registry):

    result = registry.execute(

        "calculate_annual_growth",

        valid_arguments(),
    )

    assert result.status == ToolStatus.SUCCESS


def test_ticker_normalization(registry):

    arguments = valid_arguments()

    arguments["ticker"] = " aapl "

    result = registry.execute(

        "calculate_annual_growth",

        arguments,
    )

    assert result.data["ticker"] == "AAPL"


def test_metric_alias(registry):

    arguments = valid_arguments()

    arguments["metric"] = "net sales"

    result = registry.execute(

        "calculate_annual_growth",

        arguments,
    )

    assert result.data["metric"] == "revenue"


@pytest.mark.parametrize(
    "ticker",
    ["TSLA", "", "DROP TABLE"],
)
def test_invalid_ticker(registry, ticker):

    arguments = valid_arguments()

    arguments["ticker"] = ticker

    result = registry.execute(

        "calculate_annual_growth",

        arguments,
    )

    assert result.status == ToolStatus.ERROR


def test_missing_cutoff(registry):

    arguments = valid_arguments()

    arguments.pop("as_of")

    result = registry.execute(

        "calculate_annual_growth",

        arguments,
    )

    assert result.status == ToolStatus.ERROR


def test_extra_arguments_rejected(registry):

    arguments = valid_arguments()

    arguments["sql"] = "SELECT * FROM financial_facts"

    result = registry.execute(

        "calculate_annual_growth",

        arguments,
    )

    assert result.status == ToolStatus.ERROR


def test_invalid_metric(registry):

    arguments = valid_arguments()

    arguments["metric"] = "invented_metric"

    result = registry.execute(

        "calculate_annual_growth",

        arguments,
    )

    assert result.status == ToolStatus.ERROR


@pytest.mark.parametrize("quarter", [0, 5, -1])
def test_invalid_quarter(registry, quarter):

    arguments = valid_arguments()

    arguments["quarter"] = quarter

    result = registry.execute(

        "calculate_ttm",

        arguments,
    )

    assert result.status == ToolStatus.ERROR


def test_invalid_growth_type(registry):

    arguments = valid_arguments()

    arguments["quarter"] = 2

    arguments["comparison"] = "unknown"

    result = registry.execute(

        "calculate_quarterly_growth",

        arguments,
    )

    assert result.status == ToolStatus.ERROR


def test_duplicate_comparison_companies(registry):

    result = registry.execute(

        "compare_companies",

        {

            "tickers": ["AAPL", "AAPL"],

            "metric": "revenue",

            "fiscal_year": 2025,

            "as_of": "2026-11-04",
        }
    )

    assert result.status == ToolStatus.ERROR


def test_future_reporting_date(registry):

    result = registry.execute(

        "get_financial_metric",

        {

            "ticker": "AAPL",

            "metric": "revenue",

            "start_date": "2026-01-01",

            "end_date": "2026-12-31",

            "as_of": "2026-11-04",
        }
    )

    assert result.status == ToolStatus.ERROR


def test_latency_recorded(registry):

    result = registry.execute(

        "calculate_annual_growth",

        valid_arguments(),
    )

    assert result.latency_ms >= 0


@pytest.mark.parametrize(

    "status,expected",

    [

        (ReconciliationStatus.EXACT, True),

        (ReconciliationStatus.WITHIN_TOLERANCE, True),

        (ReconciliationStatus.MISMATCH, False),

        (ReconciliationStatus.INCOMPLETE, False),

        (ReconciliationStatus.INCOMPATIBLE, False),
    ],
)
def test_integrity_policy(status, expected):

    result = SimpleNamespace(
        status=status
    )

    assert (

        FinancialIntegrityService.is_reconciled(
            result
        )

        == expected
    )


def test_missing_reconciliation():

    assert not (
        FinancialIntegrityService.is_reconciled(
            None
        )
    )
