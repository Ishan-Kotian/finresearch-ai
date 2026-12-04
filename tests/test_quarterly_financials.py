from decimal import Decimal

import pandas as pd
import pytest

from financial.metric_registry import get_metric

from financial.point_in_time import (
    PointInTimeFinancialStore,
)

from financial.quarterly_engine import (
    QuarterlyFinancialEngine,
)

from financial.quarterly_schemas import (
    QuarterlyFinancialRequest,
    QuarterlyFinancialResponse,
    QuarterlyStatus,
)

from financial.growth_engine import (
    calculate_growth,
    calculate_ttm,
)


def fact(
    value,
    start,
    end,
    metric="revenue",
    filed="2025-02-01",
    **updates,
):

    definition = get_metric(metric)

    row = {

        "ticker": "AAPL",

        "metric": metric,

        "xbrl_concept": definition.concepts[0],

        "value": value,

        "unit": definition.unit,

        "start_date": start,

        "end_date": end,

        "filed_date": filed,

        "accession": f"test-{filed}",

        "form": "10-K",

        "source_url": "https://www.sec.gov",
    }

    row.update(updates)

    return row


def engine(*rows):

    return QuarterlyFinancialEngine(

        PointInTimeFinancialStore(
            pd.DataFrame(rows)
        )
    )


def request(quarter=2, **updates):

    boundaries = {

        1: ("2024-01-01", "2024-03-31"),

        2: ("2024-04-01", "2024-06-30"),

        3: ("2024-07-01", "2024-09-30"),

        4: ("2024-10-01", "2024-12-31"),
    }

    start, end = boundaries[quarter]

    payload = {

        "ticker": "AAPL",

        "metric": "revenue",

        "fiscal_year_start": "2024-01-01",

        "quarter": quarter,

        "quarter_start": start,

        "quarter_end": end,

        "as_of": "2025-12-31",
    }

    payload.update(updates)

    return QuarterlyFinancialRequest(**payload)


def response(quarter, value, **updates):

    return QuarterlyFinancialResponse(

        request=request(quarter, **updates),

        status=QuarterlyStatus.REPORTED,

        value=Decimal(str(value)),

        unit="USD",
    )


def test_direct_quarter():

    result = engine(

        fact(25, "2024-04-01", "2024-06-30")

    ).reconstruct(request())

    assert result.status == QuarterlyStatus.REPORTED

    assert result.value == Decimal("25")


@pytest.mark.parametrize(
    "quarter,previous_end,current_end,previous,current,expected",
    [

        (2, "2024-03-31", "2024-06-30", 20, 45, 25),

        (3, "2024-06-30", "2024-09-30", 45, 75, 30),

        (4, "2024-09-30", "2024-12-31", 75, 110, 35),
    ],
)
def test_cumulative_reconstruction(
    quarter,
    previous_end,
    current_end,
    previous,
    current,
    expected,
):

    result = engine(

        fact(previous, "2024-01-01", previous_end),

        fact(current, "2024-01-01", current_end),

    ).reconstruct(request(quarter))

    assert result.status == QuarterlyStatus.DERIVED

    assert result.value == Decimal(str(expected))

    assert len(result.sources) == 2


def test_direct_preferred():

    result = engine(

        fact(20, "2024-01-01", "2024-03-31"),

        fact(45, "2024-01-01", "2024-06-30"),

        fact(26, "2024-04-01", "2024-06-30"),

    ).reconstruct(request())

    assert result.value == Decimal("26")

    assert result.status == QuarterlyStatus.REPORTED


def test_missing_cumulative_input():

    result = engine(

        fact(45, "2024-01-01", "2024-06-30"),

    ).reconstruct(request())

    assert result.value is None


def test_future_disclosure_excluded():

    result = engine(

        fact(20, "2024-01-01", "2024-03-31"),

        fact(
            45,
            "2024-01-01",
            "2024-06-30",
            filed="2026-02-01",
        ),

    ).reconstruct(request())

    assert result.value is None


def test_eps_subtraction_unsupported():

    result = engine(

        fact(
            2,
            "2024-01-01",
            "2024-03-31",
            metric="eps_diluted",
        ),

        fact(
            5,
            "2024-01-01",
            "2024-06-30",
            metric="eps_diluted",
        ),

    ).reconstruct(request(metric="eps_diluted"))

    assert result.status == QuarterlyStatus.UNSUPPORTED


def test_direct_eps_supported():

    result = engine(

        fact(
            2,
            "2024-04-01",
            "2024-06-30",
            metric="eps_diluted",
        ),

    ).reconstruct(request(metric="eps_diluted"))

    assert result.status == QuarterlyStatus.REPORTED


def test_balance_sheet_unsupported():

    result = engine(

        fact(
            100,
            None,
            "2024-06-30",
            metric="total_assets",
        ),

    ).reconstruct(request(metric="total_assets"))

    assert result.status == QuarterlyStatus.UNSUPPORTED


def test_negative_quarter_allowed():

    result = engine(

        fact(20, "2024-01-01", "2024-03-31"),

        fact(15, "2024-01-01", "2024-06-30"),

    ).reconstruct(request())

    assert result.value == Decimal("-5")


def test_changed_cumulative_value_withheld():

    result = engine(

        fact(20, "2024-01-01", "2024-03-31"),

        fact(22, "2024-01-01", "2024-03-31",
             filed="2025-03-01"),

        fact(45, "2024-01-01", "2024-06-30"),

    ).reconstruct(request())

    assert result.value is None


def test_qoq_growth():

    result = calculate_growth(

        response(2, 125),

        response(1, 100),

        "qoq",
    )

    assert result.growth_percent == Decimal("25")


def test_negative_growth():

    result = calculate_growth(

        response(2, 75),

        response(1, 100),

        "qoq",
    )

    assert result.growth_percent == Decimal("-25")


@pytest.mark.parametrize("previous", [0, -100])
def test_nonpositive_growth_base(previous):

    result = calculate_growth(

        response(2, 50),

        response(1, previous),

        "qoq",
    )

    assert result.growth_percent is None

    assert result.absolute_change is not None


def test_qoq_nonconsecutive():

    with pytest.raises(ValueError):

        calculate_growth(

            response(3, 125),

            response(1, 100),

            "qoq",
        )


def test_yoy_growth():

    previous = response(

        2,

        100,

        fiscal_year_start="2023-01-01",

        quarter_start="2023-04-01",

        quarter_end="2023-06-30",
    )

    result = calculate_growth(

        response(2, 125),

        previous,

        "yoy",
    )

    assert result.growth_percent == Decimal("25")


def test_company_mismatch():

    with pytest.raises(ValueError):

        calculate_growth(

            response(2, 125, ticker="NVDA"),

            response(1, 100),

            "qoq",
        )


def test_cutoff_mismatch():

    with pytest.raises(ValueError):

        calculate_growth(

            response(2, 125),

            response(1, 100, as_of="2025-06-30"),

            "qoq",
        )


def test_ttm():

    quarters = [

        response(1, 20),

        response(2, 25),

        response(3, 30),

        response(4, 35),
    ]

    assert calculate_ttm(quarters) == Decimal("110")


def test_ttm_requires_four_quarters():

    with pytest.raises(ValueError):

        calculate_ttm([response(1, 20)])


def test_ttm_duplicate_quarters():

    with pytest.raises(ValueError):

        calculate_ttm([

            response(1, 20),

            response(1, 20),

            response(3, 30),

            response(4, 35),
        ])


def test_ttm_unavailable_quarter():

    quarters = [

        response(1, 20),

        response(2, 25),

        response(3, 30),

        response(4, 35),
    ]

    quarters[2].status = QuarterlyStatus.UNAVAILABLE

    quarters[2].value = None

    assert calculate_ttm(quarters) is None


def test_ttm_nonadditive_metric():

    with pytest.raises(ValueError):

        calculate_ttm([

            response(
                quarter,
                2,
                metric="eps_diluted",
            )

            for quarter in range(1, 5)
        ])
