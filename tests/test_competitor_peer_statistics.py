from datetime import date

from decimal import Decimal

import pytest

from competitor.financial_schemas import (
    FinancialPeerValue,
)

from competitor.peer_statistics import (
    fiscal_comparability,
    calculate_ranks,
    summarize_metric,
)

from competitor.taxonomy import (
    RankingDirection,
)


def make_value(
    ticker,
    value,
    start=date(2025, 1, 1),
    end=date(2025, 12, 31),
):

    return FinancialPeerValue(
        ticker=ticker,
        metric="operating_margin",
        unit="ratio",
        value=value,
        period_start=start,
        period_end=end,
        evidence_ids=(
            [f"test-{ticker}"]
            if value is not None else []
        ),
    )


def test_higher_ranking():

    ranks = calculate_ranks(
        {
            "NVDA": Decimal("0.5"),
            "AMD": Decimal("0.2"),
            "MSFT": Decimal("0.4"),
        },
        RankingDirection.HIGHER,
    )

    assert ranks == {
        "NVDA": 1,
        "MSFT": 2,
        "AMD": 3,
    }


def test_lower_ranking():

    ranks = calculate_ranks(
        {
            "NVDA": Decimal("0.5"),
            "AMD": Decimal("0.2"),
        },
        RankingDirection.LOWER,
    )

    assert ranks == {
        "AMD": 1,
        "NVDA": 2,
    }


def test_tied_ranks():

    ranks = calculate_ranks(
        {
            "NVDA": Decimal("0.5"),
            "AMD": Decimal("0.5"),
            "MSFT": Decimal("0.3"),
        },
        RankingDirection.HIGHER,
    )

    assert ranks["NVDA"] == 1

    assert ranks["AMD"] == 1

    assert ranks["MSFT"] == 3


def test_unranked_metric():

    assert calculate_ranks(
        {"NVDA": Decimal("0.2")},
        RankingDirection.NONE,
    ) == {}


def test_comparable_periods():

    values = [
        make_value("NVDA", "0.5"),
        make_value("AMD", "0.2"),
    ]

    assert fiscal_comparability(values) == (
        True,
        None,
    )


def test_misaligned_fiscal_periods():

    values = [
        make_value(
            "NVDA",
            "0.5",
            start=date(2024, 2, 1),
            end=date(2025, 1, 31),
        ),
        make_value("AMD", "0.2"),
    ]

    comparable, reason = fiscal_comparability(
        values
    )

    assert not comparable

    assert "gap" in reason


def test_missing_metric_blocks_ranking():

    values = [
        make_value("NVDA", "0.5"),
        make_value("AMD", None),
    ]

    summary = summarize_metric(
        "operating_margin",
        values,
    )

    assert not summary.comparable

    assert summary.ranks == {}

    assert summary.cohort_median is None


def test_cohort_median():

    values = [
        make_value("NVDA", "0.5"),
        make_value("AMD", "0.2"),
        make_value("MSFT", "0.4"),
    ]

    summary = summarize_metric(
        "operating_margin",
        values,
    )

    assert summary.comparable

    assert summary.cohort_median == Decimal("0.4")

    assert summary.gaps_to_median["NVDA"] == (
        Decimal("0.1")
    )

    assert summary.gaps_to_median["AMD"] == (
        Decimal("-0.2")
    )


def test_even_cohort_median():

    values = [
        make_value("NVDA", "0.5"),
        make_value("AMD", "0.2"),
    ]

    summary = summarize_metric(
        "operating_margin",
        values,
    )

    assert summary.cohort_median == Decimal("0.35")


def test_missing_prior_period():

    values = [
        make_value("NVDA", "0.5"),
        make_value("AMD", "0.2"),
    ]

    comparable, reason = fiscal_comparability(
        values,
        requires_prior=True,
    )

    assert not comparable

    assert "prior" in reason
