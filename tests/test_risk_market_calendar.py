from datetime import date

import pytest

from risk.market_calendar import (
    MarketCalendarValidator,
)


@pytest.fixture(scope="module")
def validator():

    return MarketCalendarValidator()


DATES = [
    date(2024, 1, 2),
    date(2024, 1, 3),
    date(2024, 1, 4),
    date(2024, 1, 5),
]


def audit(validator, dates):

    return validator.audit(
        dates,
        date(2024, 1, 1),
        date(2024, 1, 7),
    )


def test_complete_calendar(validator):

    result = audit(validator, DATES)

    assert result.complete

    assert result.expected_sessions == 4


def test_missing_session(validator):

    result = audit(
        validator,
        DATES[:-1],
    )

    assert not result.complete

    assert result.missing_sessions == (
        date(2024, 1, 5),
    )


def test_duplicate_session(validator):

    result = audit(
        validator,
        DATES + [DATES[-1]],
    )

    assert not result.complete

    assert result.duplicate_sessions == 1


def test_unordered_sessions(validator):

    result = audit(
        validator,
        list(reversed(DATES)),
    )

    assert not result.complete

    assert not result.ordered


def test_weekend_observation(validator):

    result = audit(
        validator,
        DATES + [date(2024, 1, 6)],
    )

    assert not result.complete

    assert result.unexpected_sessions == (
        date(2024, 1, 6),
    )


def test_empty_observations(validator):

    result = audit(validator, [])

    assert not result.complete

    assert len(result.missing_sessions) == 4


def test_holiday_not_missing(validator):

    result = audit(validator, DATES)

    assert date(2024, 1, 1) not in (
        result.missing_sessions
    )


def test_reversed_window(validator):

    with pytest.raises(ValueError):

        validator.audit(
            [],
            date(2024, 2, 1),
            date(2024, 1, 1),
        )
