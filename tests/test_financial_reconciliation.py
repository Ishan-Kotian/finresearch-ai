from decimal import Decimal

import pytest

from financial.reconciliation_engine import (
    FinancialReconciliationEngine,
)

from financial.reconciliation_schemas import (
    ReconciliationStatus,
)

from financial.point_in_time_schemas import (
    FinancialFactRequest,
    FinancialFactResponse,
    FinancialFactVersion,
    FactStatus,
)

from financial.quarterly_schemas import (
    QuarterlyFinancialRequest,
    QuarterlyFinancialResponse,
    QuarterlyStatus,
)


def annual(value=110, **updates):

    payload = {
        "ticker": "AAPL",
        "metric": "revenue",
        "start_date": "2024-01-01",
        "end_date": "2024-12-31",
        "as_of": "2025-12-31",
    }

    payload.update(updates)

    request = FinancialFactRequest(**payload)

    source = FinancialFactVersion(
        ticker=request.ticker,
        metric=request.metric,
        xbrl_concept="Revenues",
        value=value,
        unit="USD",
        start_date=request.start_date,
        end_date=request.end_date,
        filed_date="2025-02-01",
        accession="test",
        form="10-K",
        source_url="https://www.sec.gov",
    )

    return FinancialFactResponse(
        request=request,
        status=FactStatus.FOUND,
        selected=source,
    )


def quarter(number, value, **updates):

    boundaries = {
        1: ("2024-01-01", "2024-03-31"),
        2: ("2024-04-01", "2024-06-30"),
        3: ("2024-07-01", "2024-09-30"),
        4: ("2024-10-01", "2024-12-31"),
    }

    start, end = boundaries[number]

    payload = {
        "ticker": "AAPL",
        "metric": "revenue",
        "fiscal_year_start": "2024-01-01",
        "quarter": number,
        "quarter_start": start,
        "quarter_end": end,
        "as_of": "2025-12-31",
    }

    payload.update(updates)

    return QuarterlyFinancialResponse(
        request=QuarterlyFinancialRequest(**payload),
        status=QuarterlyStatus.REPORTED,
        value=Decimal(str(value)),
        unit="USD",
    )


@pytest.fixture
def quarters():

    return [
        quarter(1, 20),
        quarter(2, 25),
        quarter(3, 30),
        quarter(4, 35),
    ]


@pytest.fixture
def engine():

    return FinancialReconciliationEngine(
        absolute_tolerance=Decimal("1"),
        relative_tolerance=Decimal("0"),
    )


def test_exact(engine, quarters):

    result = engine.reconcile(
        2024, annual(), quarters
    )

    assert result.status == ReconciliationStatus.EXACT

    assert result.quarterly_sum == Decimal("110")


def test_tolerance(engine, quarters):

    result = engine.reconcile(
        2024, annual(111), quarters
    )

    assert result.status == (
        ReconciliationStatus.WITHIN_TOLERANCE
    )


def test_mismatch(engine, quarters):

    result = engine.reconcile(
        2024, annual(120), quarters
    )

    assert result.status == ReconciliationStatus.MISMATCH

    assert result.difference == Decimal("10")


def test_incomplete(engine, quarters):

    result = engine.reconcile(
        2024, annual(), quarters[:3]
    )

    assert result.status == (
        ReconciliationStatus.INCOMPLETE
    )


def test_duplicate(engine, quarters):

    result = engine.reconcile(
        2024,
        annual(),
        quarters + [quarters[0]],
    )

    assert result.status == (
        ReconciliationStatus.INCOMPATIBLE
    )


def test_company_mismatch(engine, quarters):

    quarters[0] = quarter(
        1, 20, ticker="NVDA"
    )

    result = engine.reconcile(
        2024, annual(), quarters
    )

    assert result.status == (
        ReconciliationStatus.INCOMPATIBLE
    )


def test_metric_mismatch(engine, quarters):

    quarters[0] = quarter(
        1, 20, metric="net_income"
    )

    result = engine.reconcile(
        2024, annual(), quarters
    )

    assert result.status == (
        ReconciliationStatus.INCOMPATIBLE
    )


def test_cutoff_mismatch(engine, quarters):

    quarters[0] = quarter(
        1, 20, as_of="2025-06-30"
    )

    result = engine.reconcile(
        2024, annual(), quarters
    )

    assert result.status == (
        ReconciliationStatus.INCOMPATIBLE
    )


def test_quarter_gap(engine, quarters):

    quarters[1] = quarter(
        2, 25, quarter_start="2024-04-02"
    )

    result = engine.reconcile(
        2024, annual(), quarters
    )

    assert result.status == (
        ReconciliationStatus.INCOMPATIBLE
    )


def test_unavailable_annual(engine, quarters):

    response = annual()

    response.status = FactStatus.NOT_FOUND

    response.selected = None

    result = engine.reconcile(
        2024, response, quarters
    )

    assert result.status == (
        ReconciliationStatus.INCOMPLETE
    )


def test_unavailable_quarter(engine, quarters):

    quarters[0].status = QuarterlyStatus.UNAVAILABLE

    quarters[0].value = None

    result = engine.reconcile(
        2024, annual(), quarters
    )

    assert result.available_quarters == 3


def test_zero_annual_value(engine, quarters):

    result = engine.reconcile(
        2024, annual(0), quarters
    )

    assert result.relative_difference_percent is None


def test_negative_tolerance():

    with pytest.raises(ValueError):

        FinancialReconciliationEngine(
            absolute_tolerance=-1
        )


def test_nonadditive_metric(engine, quarters):

    result = engine.reconcile(
        2024,
        annual(metric="eps_diluted"),
        quarters,
    )

    assert result.status == (
        ReconciliationStatus.INCOMPATIBLE
    )


def test_unit_mismatch(engine, quarters):

    quarters[0].unit = "EUR"

    result = engine.reconcile(
        2024, annual(), quarters
    )

    assert result.status == (
        ReconciliationStatus.INCOMPATIBLE
    )
