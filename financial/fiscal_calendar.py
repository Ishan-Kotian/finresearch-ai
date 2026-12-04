from collections import defaultdict

import pandas as pd

from financial.period_classifier import (
    parse_date,
    classify_period,
    duration_days,
)

from financial.period_schemas import (
    PeriodKind,
    FiscalYearBoundary,
)


class FinancialFiscalCalendar:

    def __init__(self, facts):

        self.boundaries = self.build_boundaries(facts)

    @staticmethod
    def build_boundaries(facts):

        annual_revenue = facts[
            (facts["metric"] == "revenue")
            & (facts["form"].isin(["10-K", "10-K/A"]))
        ]

        candidates = defaultdict(set)

        for row in annual_revenue.to_dict("records"):

            start = parse_date(row["start_date"])
            end = parse_date(row["end_date"])

            if classify_period(start, end) != PeriodKind.ANNUAL:
                continue

            # Use the actual reporting end date,
            # not the filing's fiscal year.
            fiscal_year = end.year

            key = (row["ticker"], fiscal_year)

            candidates[key].add((start, end))

        boundaries = defaultdict(list)

        for (ticker, year), periods in sorted(
            candidates.items()
        ):

            # Conflicting annual boundaries are not
            # silently resolved.
            if len(periods) != 1:
                raise ValueError(
                    f"Conflicting annual periods: "
                    f"{ticker} FY{year}: {periods}"
                )

            start, end = next(iter(periods))

            boundaries[ticker].append(
                FiscalYearBoundary(
                    ticker=ticker,
                    fiscal_year=year,
                    start_date=start,
                    end_date=end,
                    duration_days=duration_days(
                        start, end
                    ),
                )
            )

        return {
            ticker: sorted(
                periods,
                key=lambda period: period.end_date,
            )
            for ticker, periods in boundaries.items()
        }

    def get_year(self, ticker, fiscal_year):

        matches = [
            boundary
            for boundary in self.boundaries.get(
                ticker.upper(), []
            )
            if boundary.fiscal_year == fiscal_year
        ]

        if len(matches) > 1:
            raise ValueError("Ambiguous fiscal year")

        return matches[0] if matches else None

    def resolve_date(self, ticker, reporting_date):

        reporting_date = parse_date(reporting_date)

        if reporting_date is None:
            return None

        matches = [
            boundary
            for boundary in self.boundaries.get(
                ticker.upper(), []
            )
            if (
                boundary.start_date
                <= reporting_date
                <= boundary.end_date
            )
        ]

        if len(matches) > 1:
            raise ValueError(
                "Overlapping fiscal-year boundaries"
            )

        return matches[0] if matches else None

    def get_available_years(self, ticker):

        return [
            boundary.fiscal_year
            for boundary in self.boundaries.get(
                ticker.upper(), []
            )
        ]

    def export(self):

        return {
            ticker: [
                boundary.model_dump(mode="json")
                for boundary in periods
            ]
            for ticker, periods
            in self.boundaries.items()
        }
