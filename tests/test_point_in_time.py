from decimal import Decimal

import pandas as pd
import pytest

from financial.point_in_time import (
    PointInTimeFinancialStore,
)

from financial.point_in_time_schemas import (
    FinancialFactRequest,
    FactStatus,
)


def fact(value=100, filed="2025-02-01", **updates):

    row = {

        "ticker": "AAPL",

        "metric": "revenue",

        "xbrl_concept": "Revenues",

        "value": value,

        "unit": "USD",

        "start_date": "2024-01-01",

        "end_date": "2024-12-31",

        "filed_date": filed,

        "accession": f"test-{filed}",

        "form": "10-K",

        "source_url": "https://www.sec.gov",
    }

    row.update(updates)

    return row


def request(**updates):

    payload = {

        "ticker": "AAPL",

        "metric": "revenue",

        "start_date": "2024-01-01",

        "end_date": "2024-12-31",

        "as_of": "2026-12-31",
    }

    payload.update(updates)

    return FinancialFactRequest(**payload)


def store(*rows):

    return PointInTimeFinancialStore(
        pd.DataFrame(rows)
    )


def test_latest_available():

    engine = store(
        fact(100),
        fact(98, "2026-02-01"),
    )

    result = engine.retrieve(request())

    assert result.status == FactStatus.FOUND

    assert result.selected.value == Decimal("98")


def test_first_available():

    engine = store(
        fact(100),
        fact(98, "2026-02-01"),
    )

    result = engine.retrieve(
        request(policy="first_available")
    )

    assert result.selected.value == Decimal("100")


def test_future_disclosure_excluded():

    engine = store(
        fact(100),
        fact(98, "2026-02-01"),
    )

    result = engine.retrieve(
        request(as_of="2025-12-31")
    )

    assert result.selected.value == Decimal("100")

    assert len(result.history) == 1

    assert not result.value_changed


def test_before_first_filing():

    result = store(fact()).retrieve(
        request(as_of="2025-01-01")
    )

    assert result.status == FactStatus.NOT_FOUND

    assert result.selected is None


def test_same_day_filing_available():

    result = store(fact()).retrieve(
        request(as_of="2025-02-01")
    )

    assert result.status == FactStatus.FOUND


def test_repeated_disclosures():

    result = store(
        fact(100),
        fact(100, "2026-02-01"),
    ).retrieve(request())

    assert result.eligible_disclosures == 2

    assert result.distinct_values == 1

    assert result.repeated_disclosures == 1

    assert not result.value_changed


def test_changed_value_detected():

    result = store(
        fact(100),
        fact(98, "2026-02-01"),
    ).retrieve(request())

    assert result.value_changed

    assert result.distinct_values == 2


def test_same_day_conflict():

    result = store(
        fact(100, accession="a"),
        fact(98, accession="b"),
    ).retrieve(request())

    assert result.status == FactStatus.CONFLICTING

    assert result.selected is None


def test_same_day_equal_values():

    result = store(
        fact(100, accession="a"),
        fact(100, accession="b"),
    ).retrieve(request())

    assert result.status == FactStatus.FOUND


def test_exact_duplicate_removed():

    row = fact()

    result = store(row, row).retrieve(request())

    assert result.eligible_disclosures == 1


def test_company_isolation():

    result = store(
        fact(100),
        fact(900, ticker="NVDA"),
    ).retrieve(request())

    assert result.selected.value == Decimal("100")


def test_metric_isolation():

    result = store(
        fact(100),
        fact(
            900,
            metric="net_income",
            xbrl_concept="NetIncomeLoss",
        ),
    ).retrieve(request())

    assert result.selected.value == Decimal("100")


def test_period_isolation():

    result = store(
        fact(100),
        fact(
            900,
            start_date="2024-10-01",
        ),
    ).retrieve(request())

    assert result.selected.value == Decimal("100")


def test_unit_isolation():

    result = store(
        fact(100),
        fact(900, unit="EUR"),
    ).retrieve(request())

    assert result.selected.value == Decimal("100")


def test_metric_alias():

    result = store(fact()).retrieve(
        request(metric="net sales")
    )

    assert result.selected.metric == "revenue"


def test_ticker_normalization():

    result = store(fact()).retrieve(
        request(ticker="aapl")
    )

    assert result.selected.ticker == "AAPL"


def test_duration_requires_start():

    with pytest.raises(ValueError):

        store(fact()).retrieve(
            request(start_date=None)
        )


def test_instant_metric():

    engine = store(
        fact(
            200,
            metric="total_assets",
            xbrl_concept="Assets",
            start_date=None,
        )
    )

    result = engine.retrieve(
        request(
            metric="total_assets",
            start_date=None,
        )
    )

    assert result.selected.value == Decimal("200")


def test_instant_rejects_start():

    with pytest.raises(ValueError):

        store(fact()).retrieve(
            request(metric="total_assets")
        )


def test_source_provenance():

    result = store(
        fact(accession="test-accession")
    ).retrieve(request())

    assert (
        result.selected.accession
        == "test-accession"
    )

    assert result.selected.source_url


def test_history_order():

    result = store(
        fact(98, "2026-02-01"),
        fact(100, "2025-02-01"),
    ).retrieve(request())

    assert (
        result.history[0].filed_date
        < result.history[1].filed_date
    )


def test_unknown_company():

    result = store(fact()).retrieve(
        request(ticker="UNKNOWN")
    )

    assert result.status == FactStatus.NOT_FOUND


def test_unknown_metric():

    with pytest.raises(ValueError):

        store(fact()).retrieve(
            request(metric="unknown")
        )


def test_concept_mismatch_excluded():

    result = store(
        fact(100),
        fact(
            900,
            xbrl_concept="NetIncomeLoss",
        ),
    ).retrieve(request())

    assert result.selected.value == Decimal("100")


def test_missing_columns():

    with pytest.raises(ValueError):

        PointInTimeFinancialStore(
            pd.DataFrame({"ticker": ["AAPL"]})
        )


def test_decimal_precision():

    result = store(
        fact("0.123456789")
    ).retrieve(request())

    assert (
        result.selected.value
        == Decimal("0.123456789")
    )


def test_future_period_excluded():

    result = store(fact()).retrieve(
        request(as_of="2024-06-01")
    )

    assert result.status == FactStatus.NOT_FOUND


def test_overlapping_concepts_conflict():

    result = store(
        fact(100),
        fact(
            101,
            xbrl_concept=(
                "RevenueFromContractWithCustomer"
                "ExcludingAssessedTax"
            ),
        ),
    ).retrieve(request())

    assert result.status == FactStatus.CONFLICTING
