import pandas as pd

from financial.period_classifier import (
    parse_date,
    duration_days,
    classify_period,
)

from financial.period_schemas import (
    PeriodKind,
    ResolvedPeriod,
)


QUARTER_RANGES = {
    1: (80, 105),
    2: (165, 200),
    3: (250, 295),
    4: (350, 385),
}


def resolve_quarter(boundary, end_date):

    elapsed = duration_days(
        boundary.start_date,
        end_date,
    )

    matches = [
        quarter
        for quarter, (minimum, maximum)
        in QUARTER_RANGES.items()
        if minimum <= elapsed <= maximum
    ]

    return matches[0] if len(matches) == 1 else None


class FinancialPeriodResolver:

    def __init__(self, calendar):

        self.calendar = calendar

    def resolve(self, record):

        ticker = record["ticker"].upper()

        start = parse_date(record["start_date"])
        end = parse_date(record["end_date"])

        kind = classify_period(start, end)

        days = (
            duration_days(start, end)
            if start is not None
            else None
        )

        warnings = []

        filing_year = record.get("fiscal_year")

        if pd.isna(filing_year):
            filing_year = None
        else:
            filing_year = int(filing_year)

        filing_period = record.get("fiscal_period")

        if pd.isna(filing_period):
            filing_period = None

        result = ResolvedPeriod(
            ticker=ticker,
            period_kind=kind,
            start_date=start,
            end_date=end,
            duration_days=days,
            filing_fiscal_year=filing_year,
            filing_fiscal_period=filing_period,
            resolution_method="unresolved",
        )

        boundary = self.calendar.resolve_date(
            ticker,
            end,
        )

        if boundary is None:

            warnings.append(
                "No observed fiscal-year boundary"
            )

            result.warnings = warnings

            return result

        if (
            start is not None
            and start < boundary.start_date
        ):

            result.warnings = [
                "Reporting period crosses fiscal years"
            ]

            return result

        result.fiscal_year = boundary.fiscal_year

        result.resolution_method = (
            "observed_annual_boundary"
        )

        quarter = resolve_quarter(boundary, end)

        if kind == PeriodKind.ANNUAL:

            if (
                start == boundary.start_date
                and end == boundary.end_date
            ):

                result.fiscal_quarter = 4

            else:

                result.fiscal_year = None

                result.resolution_method = "unresolved"

                warnings.append(
                    "Annual period does not match boundary"
                )

        elif kind == PeriodKind.YTD_6M:

            if start == boundary.start_date and quarter == 2:
                result.fiscal_quarter = 2
            else:
                warnings.append(
                    "Six-month YTD boundary mismatch"
                )

        elif kind == PeriodKind.YTD_9M:

            if start == boundary.start_date and quarter == 3:
                result.fiscal_quarter = 3
            else:
                warnings.append(
                    "Nine-month YTD boundary mismatch"
                )

        elif kind == PeriodKind.QUARTER:

            if quarter == 1 and start != boundary.start_date:
                warnings.append("First-quarter start mismatch")
            else:
                result.fiscal_quarter = quarter

        elif kind == PeriodKind.INSTANT:

            result.fiscal_quarter = quarter

        else:

            warnings.append(
                "Nonstandard reporting duration"
            )

        if (
            result.fiscal_year is not None
            and filing_year is not None
            and result.fiscal_year != filing_year
        ):

            warnings.append(
                "Historical comparative disclosure"
            )

        if result.fiscal_quarter is None:

            warnings.append(
                "Fiscal quarter unresolved"
            )

        result.warnings = warnings

        return result
