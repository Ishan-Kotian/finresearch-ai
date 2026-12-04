from decimal import Decimal

import pandas as pd
import pytest

from financial.metric_registry import get_metric

from financial.point_in_time import (
    PointInTimeFinancialStore,
)

from financial.statement_engine import (
    FinancialStatementEngine,
)

from financial.statement_schemas import (
    FinancialStatementRequest,
)

from financial.point_in_time_schemas import FactStatus


def fact(metric, value, **updates):

    definition = get_metric(metric)

    row = {

        "ticker": "AAPL",

        "metric": metric,

        "xbrl_concept": definition.concepts[0],

        "value": value,

        "unit": definition.unit,

        "start_date": (
            None
            if definition.period_type.value == "instant"
            else "2024-01-01"
        ),

        "end_date": "2024-12-31",

        "filed_date": "2025-02-01",

        "accession": "test-accession",

        "form": "10-K",

        "source_url": "https://www.sec.gov",
    }

    row.update(updates)

    return row


def request(**updates):

    payload = {

        "ticker": "AAPL",

        "start_date": "2024-01-01",

        "end_date": "2024-12-31",

        "as_of": "2025-12-31",
    }

    payload.update(updates)

    return FinancialStatementRequest(**payload)


@pytest.fixture
def facts():

    return [

        fact("revenue", 100),

        fact("gross_profit", 60),

        fact("operating_income", 30),

        fact("net_income", 20),

        fact("eps_diluted", 2),

        fact("rd_expense", 10),

        fact("operating_cash_flow", 40),

        fact("capital_expenditure", 15),

        fact("total_assets", 200),

        fact("total_liabilities", 100),

        fact("shareholders_equity", 100),

        fact("cash_equivalents", 25),

        fact(
            "total_assets",
            100,
            end_date="2023-12-31",
            filed_date="2024-02-01",
        ),

        fact(
            "shareholders_equity",
            60,
            end_date="2023-12-31",
            filed_date="2024-02-01",
        ),
    ]


def engine(rows):

    return FinancialStatementEngine(

        PointInTimeFinancialStore(
            pd.DataFrame(rows)
        )
    )


@pytest.fixture
def result(facts):

    return engine(facts).reconstruct(request())


def derived(result, metric):

    return next(

        item

        for item in result.derived_metrics

        if item.metric == metric
    )


def test_income_statement_count(result):

    assert len(result.income_statement) == 6


def test_balance_sheet_count(result):

    assert len(result.balance_sheet) == 4


def test_cash_flow_count(result):

    assert len(result.cash_flow_statement) == 2


def test_full_coverage(result):

    assert result.available_metrics == 12

    assert result.coverage_rate == 1


def test_gross_margin(result):

    assert derived(
        result, "gross_margin"
    ).value == Decimal("60")


def test_operating_margin(result):

    assert derived(
        result, "operating_margin"
    ).value == Decimal("30")


def test_net_margin(result):

    assert derived(
        result, "net_profit_margin"
    ).value == Decimal("20")


def test_free_cash_flow(result):

    assert derived(
        result, "free_cash_flow"
    ).value == Decimal("25")


def test_rd_intensity(result):

    assert derived(
        result, "rd_intensity"
    ).value == Decimal("10")


def test_roa(result):

    assert derived(
        result, "return_on_assets"
    ).value.quantize(
        Decimal("0.01")
    ) == Decimal("13.33")


def test_roe(result):

    assert derived(
        result, "return_on_equity"
    ).value == Decimal("25")


def test_missing_gross_profit(facts):

    rows = [
        row for row in facts
        if row["metric"] != "gross_profit"
    ]

    result = engine(rows).reconstruct(request())

    assert "gross_profit" in result.missing_metrics

    assert derived(
        result, "gross_margin"
    ).value is None


def test_missing_capex(facts):

    rows = [
        row for row in facts
        if row["metric"] != "capital_expenditure"
    ]

    result = engine(rows).reconstruct(request())

    assert derived(
        result, "free_cash_flow"
    ).value is None


def test_missing_opening_assets(facts):

    rows = [

        row for row in facts

        if not (
            row["metric"] == "total_assets"
            and row["end_date"] == "2023-12-31"
        )
    ]

    result = engine(rows).reconstruct(request())

    assert derived(
        result, "return_on_assets"
    ).value is None


def test_zero_revenue(facts):

    rows = [

        {**row, "value": 0}

        if row["metric"] == "revenue"

        else row

        for row in facts
    ]

    result = engine(rows).reconstruct(request())

    assert derived(
        result, "gross_margin"
    ).value is None


def test_source_provenance(result):

    metric = derived(result, "free_cash_flow")

    assert len(metric.sources) == 2

    assert all(
        source.source_url
        for source in metric.sources
    )


def test_future_revision_excluded(facts):

    facts.append(

        fact(
            "revenue",
            900,
            filed_date="2026-02-01",
        )
    )

    result = engine(facts).reconstruct(request())

    assert derived(
        result, "gross_margin"
    ).value == Decimal("60")


def test_conflicting_revenue(facts):

    facts.append(

        fact(
            "revenue",
            900,
            accession="conflicting-accession",
        )
    )

    result = engine(facts).reconstruct(request())

    assert "revenue" in result.conflicting_metrics

    assert derived(
        result, "gross_margin"
    ).value is None


def test_quarterly_roa_not_calculated(facts):

    result = engine(facts).reconstruct(

        request(start_date="2024-10-01")
    )

    assert result.period_kind == "quarter"

    assert not any(

        item.metric == "return_on_assets"

        for item in result.derived_metrics
    )


def test_invalid_period():

    with pytest.raises(ValueError):

        request(start_date="2025-01-01")


def test_future_reporting_period():

    with pytest.raises(ValueError):

        request(as_of="2024-06-01")


def test_cutoff_before_filing(facts):

    result = engine(facts).reconstruct(

        request(as_of="2025-01-01")
    )

    assert result.available_metrics == 0


def test_derived_inputs(result):

    metric = derived(result, "free_cash_flow")

    assert metric.inputs == {

        "operating_cash_flow": Decimal("40"),

        "capital_expenditure": Decimal("15"),
    }


def test_instant_balance_sheet_dates(result):

    assert all(

        item.source.start_date is None

        for item in result.balance_sheet
    )


def test_no_future_sources(result):

    for metric in result.derived_metrics:

        for source in metric.sources:

            assert (
                source.filed_date
                <= result.request.as_of
            )
