import re

from datetime import date, timedelta

from dataclasses import dataclass


@dataclass(frozen=True)
class CompetitorPeriods:

    fiscal_year: int | None

    market_start: date | None

    market_end: date | None

    remaining_text: str


FISCAL_PATTERN = (
    r"\b(?:fy\s*|fiscal\s+year\s+)"
    r"(20\d{2})\b"
)

ISO_PATTERN = r"\b\d{4}-\d{2}-\d{2}\b"

YEAR_PATTERN = r"\b20\d{2}\b"

TRAILING_PATTERN = (
    r"\b(?:last|past|trailing)\s+"
    r"(\d+)\s+(days?|weeks?)\b"
)

YTD_PATTERN = r"\b(?:ytd|year.to.date)\b"


def resolve_competitor_periods(
    question,
    as_of,
    financial_requested,
    market_requested,
):

    text = question.lower()

    fiscal_matches = re.findall(
        FISCAL_PATTERN,
        text,
    )

    if len(fiscal_matches) > 1:

        raise ValueError(
            "Specify exactly one fiscal year"
        )

    fiscal_year = (
        int(fiscal_matches[0])
        if fiscal_matches
        else None
    )

    text = re.sub(
        FISCAL_PATTERN,
        " ",
        text,
    )

    if financial_requested and fiscal_year is None:

        raise ValueError(
            "Financial research requires an explicit FY"
        )

    if not financial_requested and fiscal_year is not None:

        raise ValueError(
            "Fiscal-year qualifier requires financial metrics"
        )

    if fiscal_year is not None and fiscal_year > as_of.year:

        raise ValueError("Future fiscal year")

    iso_dates = re.findall(
        ISO_PATTERN,
        text,
    )

    text_without_iso = re.sub(
        ISO_PATTERN,
        " ",
        text,
    )

    years = re.findall(
        YEAR_PATTERN,
        text_without_iso,
    )

    trailing = re.findall(
        TRAILING_PATTERN,
        text_without_iso,
    )

    ytd = re.findall(
        YTD_PATTERN,
        text_without_iso,
    )

    period_types = sum([
        bool(iso_dates),
        bool(years),
        bool(trailing),
        bool(ytd),
    ])

    if not market_requested:

        if period_types:

            raise ValueError(
                "Unsupported date qualifier for selected domains"
            )

        return CompetitorPeriods(
            fiscal_year=fiscal_year,
            market_start=None,
            market_end=None,
            remaining_text=text,
        )

    if period_types != 1:

        raise ValueError(
            "Specify one unambiguous market period"
        )

    if iso_dates:

        if len(iso_dates) != 2:

            raise ValueError(
                "Exactly two market dates required"
            )

        start, end = map(
            date.fromisoformat,
            iso_dates,
        )

        text = text_without_iso

    elif years:

        if len(years) != 1:

            raise ValueError(
                "Specify one calendar year"
            )

        year = int(years[0])

        start = date(year, 1, 1)

        end = date(year, 12, 31)

        text = re.sub(
            YEAR_PATTERN,
            " ",
            text,
        )

    elif trailing:

        if len(trailing) != 1:

            raise ValueError(
                "Specify one trailing period"
            )

        amount, unit = trailing[0]

        days = int(amount)

        if unit.startswith("week"):
            days *= 7

        if not 1 <= days <= 3650:

            raise ValueError(
                "Unsupported trailing period"
            )

        end = as_of

        start = end - timedelta(days=days - 1)

        text = re.sub(
            TRAILING_PATTERN,
            " ",
            text,
        )

    else:

        if len(ytd) != 1:

            raise ValueError("Ambiguous YTD period")

        start = date(as_of.year, 1, 1)

        end = as_of

        text = re.sub(
            YTD_PATTERN,
            " ",
            text,
        )

    if not start <= end <= as_of:

        raise ValueError(
            "Market period exceeds trusted cutoff "
            "or has reversed dates"
        )

    return CompetitorPeriods(
        fiscal_year=fiscal_year,
        market_start=start,
        market_end=end,
        remaining_text=text,
    )
