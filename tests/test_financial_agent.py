import pytest

from types import SimpleNamespace

from agents.schemas import AgentResearchRequest

from agents.tools.guard import (
    FinancialToolGuard,
    fingerprint_call,
)

from agents.financial_evidence import (
    collect_sources,
    compact_tool_result,
)

from financial.tools.schemas import (
    FinancialMetricInput,
    FinancialToolResult,
    ToolStatus,
)


class FakeRegistry:

    def __init__(self):

        self.calls = 0

        self.tools = {

            "get_financial_metric": SimpleNamespace(
                input_schema=FinancialMetricInput
            )
        }

    def execute(self, name, arguments):

        self.calls += 1

        return FinancialToolResult(

            tool_name=name,

            status=ToolStatus.SUCCESS,

            data={
                "value": "130497000000",
                "unit": "USD",
            },
        )


@pytest.fixture
def registry():

    return FakeRegistry()


@pytest.fixture
def request_data():

    return AgentResearchRequest(

        question="NVIDIA annual revenue",

        tickers=["NVDA"],

        as_of="2026-11-04",
    )


def make_call(**updates):

    arguments = {

        "ticker": "NVDA",

        "metric": "revenue",

        "start_date": "2024-01-29",

        "end_date": "2025-01-26",

        "as_of": "2026-11-04",
    }

    arguments.update(updates)

    return {

        "id": "call-1",

        "name": "get_financial_metric",

        "args": arguments,
    }


def test_valid_tool_execution(registry, request_data):

    guard = FinancialToolGuard(registry)

    result = guard.execute(
        make_call(),
        request_data,
        set(),
    )

    assert result.status == "success"

    assert result.executed

    assert registry.calls == 1


@pytest.mark.parametrize(
    "cutoff",
    [
        "2026-11-05",
        "2027-01-01",
        "2025-01-01",
    ],
)
def test_cutoff_guard(registry, request_data, cutoff):

    guard = FinancialToolGuard(registry)

    result = guard.execute(

        make_call(as_of=cutoff),

        request_data,

        set(),
    )

    assert result.status == "blocked"

    assert not result.executed

    assert registry.calls == 0


def test_company_scope_guard(registry, request_data):

    guard = FinancialToolGuard(registry)

    result = guard.execute(

        make_call(ticker="AAPL"),

        request_data,

        set(),
    )

    assert result.status == "blocked"

    assert registry.calls == 0


def test_unknown_tool(registry, request_data):

    call = make_call()

    call["name"] = "execute_sql"

    result = FinancialToolGuard(registry).execute(
        call,
        request_data,
        set(),
    )

    assert result.status == "blocked"

    assert registry.calls == 0


def test_invalid_metric(registry, request_data):

    result = FinancialToolGuard(registry).execute(

        make_call(metric="fake_metric"),

        request_data,

        set(),
    )

    assert result.status == "error"

    assert registry.calls == 0


def test_extra_arguments(registry, request_data):

    result = FinancialToolGuard(registry).execute(

        make_call(sql="SELECT 1"),

        request_data,

        set(),
    )

    assert result.status == "error"

    assert registry.calls == 0


def test_duplicate_call(registry, request_data):

    guard = FinancialToolGuard(registry)

    seen = set()

    first = guard.execute(
        make_call(),
        request_data,
        seen,
    )

    second = guard.execute(
        make_call(),
        request_data,
        seen,
    )

    assert first.status == "success"

    assert second.status == "duplicate"

    assert registry.calls == 1


def test_duplicate_normalized_ticker(registry, request_data):

    guard = FinancialToolGuard(registry)

    seen = set()

    guard.execute(
        make_call(),
        request_data,
        seen,
    )

    result = guard.execute(

        make_call(ticker=" nvda "),

        request_data,

        seen,
    )

    assert result.status == "duplicate"


def test_fingerprint_order_independence():

    assert fingerprint_call(

        "tool",

        {"a": 1, "b": 2},

    ) == fingerprint_call(

        "tool",

        {"b": 2, "a": 1},
    )


def test_fingerprint_distinct_arguments():

    assert fingerprint_call(

        "tool",

        {"a": 1},

    ) != fingerprint_call(

        "tool",

        {"a": 2},
    )


def test_source_collection():

    source = {

        "ticker": "NVDA",

        "accession": "123",

        "source_url": "https://www.sec.gov/example",

        "filed_date": "2025-02-26",
    }

    data = {

        "selected": source,

        "history": [source],
    }

    assert len(collect_sources(data)) == 1


def test_nested_sources():

    data = {

        "quarters": [

            {

                "sources": [

                    {

                        "accession": "123",

                        "source_url": "https://www.sec.gov/example",
                    }
                ]
            }
        ]
    }

    assert len(collect_sources(data)) == 1


def test_missing_provenance():

    assert collect_sources(
        {"value": "100"}
    ) == []


def test_compact_result(registry, request_data):

    execution = FinancialToolGuard(registry).execute(

        make_call(),

        request_data,

        set(),
    )

    compact = compact_tool_result(execution)

    assert "130497000000" in compact

    assert "success" in compact


def test_large_result_compaction(registry, request_data):

    execution = FinancialToolGuard(registry).execute(

        make_call(),

        request_data,

        set(),
    )

    execution.data["large"] = "x" * 10000

    compact = compact_tool_result(execution)

    assert len(compact) < 3000

    assert "retained in application state" in compact


def test_history_removed_from_model_context(
    registry,
    request_data,
):

    execution = FinancialToolGuard(registry).execute(

        make_call(),

        request_data,

        set(),
    )

    execution.data["history"] = [
        {"value": "123"}
    ]

    assert '"history"' not in compact_tool_result(
        execution
    )


def test_invalid_arguments_type(registry, request_data):

    call = make_call()

    call["args"] = "invalid"

    result = FinancialToolGuard(registry).execute(
        call,
        request_data,
        set(),
    )

    assert result.status == "error"

    assert registry.calls == 0


def test_future_reporting_period(registry, request_data):

    result = FinancialToolGuard(registry).execute(

        make_call(end_date="2027-01-01"),

        request_data,

        set(),
    )

    assert result.status == "error"

    assert registry.calls == 0


def test_missing_information_cutoff(registry, request_data):

    call = make_call()

    del call["args"]["as_of"]

    result = FinancialToolGuard(registry).execute(
        call,
        request_data,
        set(),
    )

    assert result.status == "blocked"

    assert not result.executed

    assert registry.calls == 0


@pytest.mark.parametrize(
    "cutoff",
    [
        None,
        "",
        "tomorrow",
        "2026-13-01",
        "2026-11-04T00:00:00",
    ],
)
def test_malformed_information_cutoff(
    registry,
    request_data,
    cutoff,
):

    result = FinancialToolGuard(registry).execute(
        make_call(as_of=cutoff),
        request_data,
        set(),
    )

    assert result.status == "blocked"

    assert not result.executed

    assert registry.calls == 0


def test_cutoff_policy_precedes_schema_validation(
    registry,
    request_data,
):

    result = FinancialToolGuard(registry).execute(

        make_call(
            as_of="2025-01-01",
            metric="invalid_metric",
        ),

        request_data,

        set(),
    )

    assert result.status == "blocked"

    assert not result.executed

    assert registry.calls == 0

    assert any(
        "trusted request" in warning
        for warning in result.warnings
    )
