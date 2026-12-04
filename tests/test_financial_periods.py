import pandas as pd
import pytest

from financial.period_classifier import (
    parse_date,
    duration_days,
    classify_period,
)

from financial.period_schemas import PeriodKind

from financial.fiscal_calendar import (
    FinancialFiscalCalendar,
)

from financial.period_resolver import (
    FinancialPeriodResolver,
)


@pytest.fixture
def calendar():

    facts = pd.DataFrame([{
        "ticker": "AAPL",
        "metric": "revenue",
        "form": "10-K",
        "start_date": "2019-09-29",
        "end_date": "2020-09-26",
        "fiscal_year": 2022,
    }])

    return FinancialFiscalCalendar(facts)


@pytest.fixture
def resolver(calendar):

    return FinancialPeriodResolver(calendar)


def record(start, end, year=2020, period="FY"):

    return {
        "ticker": "AAPL",
        "start_date": start,
        "end_date": end,
        "fiscal_year": year,
        "fiscal_period": period,
    }


@pytest.mark.parametrize(
    "start,end,expected",
    [
        (None, "2024-12-31", PeriodKind.INSTANT),
        ("2024-01-01", "2024-03-31", PeriodKind.QUARTER),
        ("2024-01-01", "2024-06-30", PeriodKind.YTD_6M),
        ("2024-01-01", "2024-09-30", PeriodKind.YTD_9M),
        ("2024-01-01", "2024-12-31", PeriodKind.ANNUAL),
        ("2022-09-25", "2023-09-30", PeriodKind.ANNUAL),
        ("2024-01-01", "2024-01-31", PeriodKind.OTHER),
    ],
)
def test_period_classification(start, end, expected):

    assert classify_period(start, end) == expected


def test_missing_date():

    assert parse_date(None) is None


def test_invalid_duration():

    with pytest.raises(ValueError):

        duration_days(
            "2025-01-01",
            "2024-01-01",
        )


def test_missing_end_date():

    with pytest.raises(ValueError):

        classify_period(None, None)


def test_inclusive_duration():

    assert duration_days(
        "2024-01-01",
        "2024-01-01",
    ) == 1


def test_52_week_year():

    assert duration_days(
        "2019-09-29",
        "2020-09-26",
    ) == 364


def test_53_week_year():

    assert duration_days(
        "2022-09-25",
        "2023-09-30",
    ) == 371


def test_calendar_actual_year(calendar):

    assert calendar.get_available_years("AAPL") == [2020]


def test_calendar_unknown_company(calendar):

    assert calendar.get_available_years("NVDA") == []


def test_historical_comparative(resolver):

    result = resolver.resolve(
        record(
            "2019-09-29",
            "2020-09-26",
            year=2022,
        )
    )

    assert result.fiscal_year == 2020

    assert result.filing_fiscal_year == 2022

    assert (
        "Historical comparative disclosure"
        in result.warnings
    )


def test_annual_resolution(resolver):

    result = resolver.resolve(
        record(
            "2019-09-29",
            "2020-09-26",
        )
    )

    assert result.period_kind == PeriodKind.ANNUAL

    assert result.fiscal_quarter == 4


@pytest.mark.parametrize(
    "start,end,quarter",
    [
        ("2019-09-29", "2019-12-28", 1),
        ("2019-12-29", "2020-03-28", 2),
        ("2020-03-29", "2020-06-27", 3),
        ("2020-06-28", "2020-09-26", 4),
    ],
)
def test_standalone_quarters(
    resolver, start, end, quarter
):

    result = resolver.resolve(record(start, end))

    assert result.fiscal_year == 2020

    assert result.fiscal_quarter == quarter

    assert result.period_kind == PeriodKind.QUARTER


def test_six_month_ytd(resolver):

    result = resolver.resolve(
        record("2019-09-29", "2020-03-28")
    )

    assert result.period_kind == PeriodKind.YTD_6M

    assert result.fiscal_quarter == 2


def test_nine_month_ytd(resolver):

    result = resolver.resolve(
        record("2019-09-29", "2020-06-27")
    )

    assert result.period_kind == PeriodKind.YTD_9M

    assert result.fiscal_quarter == 3


def test_instant_year_end(resolver):

    result = resolver.resolve(
        record(None, "2020-09-26")
    )

    assert result.period_kind == PeriodKind.INSTANT

    assert result.fiscal_year == 2020

    assert result.fiscal_quarter == 4


def test_unobserved_fiscal_year(resolver):

    result = resolver.resolve(
        record("2024-01-01", "2024-12-31")
    )

    assert result.fiscal_year is None

    assert result.resolution_method == "unresolved"


def test_cross_year_period(resolver):

    result = resolver.resolve(
        record("2019-08-01", "2020-03-28")
    )

    assert result.fiscal_year is None


def test_duplicate_annual_disclosures():

    row = {
        "ticker": "AAPL",
        "metric": "revenue",
        "form": "10-K",
        "start_date": "2019-09-29",
        "end_date": "2020-09-26",
    }

    facts = pd.DataFrame([row, row, row])

    calendar = FinancialFiscalCalendar(facts)

    assert len(calendar.boundaries["AAPL"]) == 1


def test_conflicting_annual_boundaries():

    row = {
        "ticker": "AAPL",
        "metric": "revenue",
        "form": "10-K",
        "start_date": "2019-09-29",
        "end_date": "2020-09-26",
    }

    conflicting = {
        **row,
        "start_date": "2019-09-28",
    }

    with pytest.raises(ValueError):

        FinancialFiscalCalendar(
            pd.DataFrame([row, conflicting])
        )
