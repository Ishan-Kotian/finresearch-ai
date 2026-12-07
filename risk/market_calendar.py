from dataclasses import dataclass
from datetime import date

import pandas_market_calendars as mcal

from risk.market_settings import EXCHANGE_CALENDAR


@dataclass(frozen=True)
class CalendarAudit:

    expected_sessions: int

    observed_sessions: int

    missing_sessions: tuple[date, ...]

    unexpected_sessions: tuple[date, ...]

    duplicate_sessions: int

    ordered: bool

    @property
    def complete(self):

        return (
            self.expected_sessions > 0
            and not self.missing_sessions
            and not self.unexpected_sessions
            and self.duplicate_sessions == 0
            and self.ordered
        )


class MarketCalendarValidator:

    def __init__(self):

        self.calendar = mcal.get_calendar(
            EXCHANGE_CALENDAR
        )

    def audit(
        self,
        observed_dates,
        start_date,
        end_date,
    ):

        if start_date > end_date:

            raise ValueError(
                "Invalid calendar audit period"
            )

        schedule = self.calendar.schedule(
            start_date=start_date,
            end_date=end_date,
        )

        expected = {
            timestamp.date()
            for timestamp in schedule.index
        }

        observed = list(observed_dates)

        observed_set = set(observed)

        ordered = all(
            current > previous
            for previous, current in zip(
                observed,
                observed[1:],
            )
        )

        return CalendarAudit(
            expected_sessions=len(expected),
            observed_sessions=len(observed),
            missing_sessions=tuple(
                sorted(expected - observed_set)
            ),
            unexpected_sessions=tuple(
                sorted(observed_set - expected)
            ),
            duplicate_sessions=(
                len(observed) - len(observed_set)
            ),
            ordered=ordered,
        )
