import re

from datetime import date, timedelta

from pydantic import BaseModel


class MarketDateRange(BaseModel):

    start_date: date

    end_date: date

    interpretation: str


class MarketTemporalResolver:

    def resolve(self, question, as_of):

        text = question.lower()

        explicit_dates = re.findall(
            r"\b\d{4}-\d{2}-\d{2}\b",
            text,
        )

        if explicit_dates:

            if len(explicit_dates) != 2:

                raise ValueError(
                    "Exactly two ISO dates are required"
                )

            start, end = [
                date.fromisoformat(value)
                for value in explicit_dates
            ]

            interpretation = "explicit_date_range"

        else:

            years = set(
                int(value)
                for value in re.findall(
                    r"\b20\d{2}\b",
                    text,
                )
            )

            trailing = re.search(
                r"\b(?:last|past|trailing)\s+"
                r"(\d+)\s+(days?|weeks?|months?|years?)\b",
                text,
            )

            ytd = bool(
                re.search(
                    r"\b(ytd|year.to.date)\b",
                    text,
                )
            )

            if len(years) > 1:

                raise ValueError(
                    "Multiple calendar years are ambiguous"
                )

            if trailing and (years or ytd):

                raise ValueError(
                    "Conflicting temporal expressions"
                )

            if ytd:

                year = next(iter(years), as_of.year)

                if year != as_of.year:

                    raise ValueError(
                        "Historical YTD requires explicit dates"
                    )

                start = date(year, 1, 1)

                end = as_of

                interpretation = "year_to_date"

            elif trailing:

                amount = int(trailing.group(1))

                unit = trailing.group(2).rstrip("s")

                if not 1 <= amount <= 3650:

                    raise ValueError(
                        "Unsupported trailing period"
                    )

                if unit in {"month", "year"}:

                    raise ValueError(
                        "Use explicit dates for calendar "
                        "month or year offsets"
                    )

                days = amount * (
                    7 if unit == "week" else 1
                )

                if days > 3650:

                    raise ValueError(
                        "Trailing period exceeds limit"
                    )

                end = as_of

                start = end - timedelta(days=days - 1)

                interpretation = "trailing_calendar_days"

            elif years:

                year = next(iter(years))

                start = date(year, 1, 1)

                end = min(
                    date(year, 12, 31),
                    as_of,
                )

                interpretation = "calendar_year"

            else:

                raise ValueError(
                    "Specify an analysis period"
                )

        if start > end:

            raise ValueError(
                "Start date exceeds end date"
            )

        if end > as_of:

            raise ValueError(
                "Analysis period exceeds trusted cutoff"
            )

        return MarketDateRange(
            start_date=start,
            end_date=end,
            interpretation=interpretation,
        )
