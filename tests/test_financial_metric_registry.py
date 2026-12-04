import pandas as pd
import pytest

from financial.metric_registry import (
    METRIC_REGISTRY,
    resolve_metric,
    get_metric,
    get_metric_by_concept,
    list_metrics,
)

from financial.fact_validation import (
    validate_fact,
    validate_dataframe,
)


def sample_fact():

    return {
        "ticker": "AAPL",
        "metric": "revenue",
        "xbrl_concept": "Revenues",
        "value": 100000000,
        "unit": "USD",
        "start_date": "2024-01-01",
        "end_date": "2024-12-31",
        "filed_date": "2025-02-01",
        "accession": "test-accession",
        "source_url": "https://www.sec.gov",
    }


def test_registry_size():

    assert len(METRIC_REGISTRY) == 12


@pytest.mark.parametrize(
    "alias,expected",
    [
        ("net sales", "revenue"),
        ("CAPEX", "capital_expenditure"),
        ("operating profit", "operating_income"),
        ("diluted EPS", "eps_diluted"),
        ("R&D", "rd_expense"),
        ("cash flow from operations", "operating_cash_flow"),
        ("shareholders_equity", "shareholders_equity"),
        ("shareholders' equity", "shareholders_equity"),
    ],
)
def test_alias_resolution(alias, expected):

    assert resolve_metric(alias) == expected


def test_unknown_metric():

    with pytest.raises(ValueError):

        resolve_metric("unknown metric")


def test_revenue_concepts():

    for concept in [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
    ]:

        assert get_metric_by_concept(
            concept
        ).metric == "revenue"


def test_unknown_concept():

    with pytest.raises(ValueError):

        get_metric_by_concept("UnknownConcept")


def test_eps_unit():

    assert get_metric("diluted eps").unit == "USD/shares"


def test_income_statement_count():

    assert len(list_metrics("income_statement")) == 6


def test_balance_sheet_count():

    assert len(list_metrics("balance_sheet")) == 4


def test_cash_flow_count():

    assert len(list_metrics("cash_flow")) == 2


def test_valid_fact():

    assert validate_fact(sample_fact()) == []


def test_invalid_unit():

    record = sample_fact()

    record["unit"] = "EUR"

    assert "Reporting unit mismatch" in validate_fact(record)


def test_invalid_concept():

    record = sample_fact()

    record["xbrl_concept"] = "NetIncomeLoss"

    assert "XBRL concept mismatch" in validate_fact(record)


def test_missing_duration_start():

    record = sample_fact()

    record["start_date"] = None

    assert (
        "Duration metric missing start date"
        in validate_fact(record)
    )


def test_invalid_date_range():

    record = sample_fact()

    record["start_date"] = "2025-01-01"

    assert (
        "Invalid reporting date range"
        in validate_fact(record)
    )


def test_filing_before_period_end():

    record = sample_fact()

    record["filed_date"] = "2024-06-01"

    assert (
        "Filing precedes reporting period end"
        in validate_fact(record)
    )


def test_instant_metric():

    record = sample_fact()

    record.update({
        "metric": "total_assets",
        "xbrl_concept": "Assets",
        "start_date": None,
    })

    assert validate_fact(record) == []


def test_instant_metric_with_start():

    record = sample_fact()

    record.update({
        "metric": "total_assets",
        "xbrl_concept": "Assets",
    })

    assert (
        "Instant metric has a start date"
        in validate_fact(record)
    )


def test_negative_net_income_allowed():

    record = sample_fact()

    record.update({
        "metric": "net_income",
        "xbrl_concept": "NetIncomeLoss",
        "value": -100,
    })

    assert validate_fact(record) == []


def test_negative_capex_flagged():

    record = sample_fact()

    record.update({
        "metric": "capital_expenditure",
        "xbrl_concept":
            "PaymentsToAcquirePropertyPlantAndEquipment",
        "value": -100,
    })

    assert (
        "Unexpected negative value"
        in validate_fact(record)
    )


def test_invalid_numeric_value():

    record = sample_fact()

    record["value"] = float("nan")

    assert (
        "Invalid financial value"
        in validate_fact(record)
    )


def test_dataframe_quarantine():

    good = sample_fact()

    bad = sample_fact()

    bad["unit"] = "EUR"

    valid, rejected = validate_dataframe(
        pd.DataFrame([good, bad])
    )

    assert len(valid) == 1

    assert len(rejected) == 1


def test_missing_dataset_columns():

    with pytest.raises(ValueError):

        validate_dataframe(
            pd.DataFrame({"ticker": ["AAPL"]})
        )
