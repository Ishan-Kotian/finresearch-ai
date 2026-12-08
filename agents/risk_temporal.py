import re

from datetime import date

from agents.market_temporal import (
    MarketTemporalResolver,
)


FISCAL_PATTERN = (
    r"\b(?:FY|fiscal\s+year\s*)"
    r"\s*(20\d{2})\b"
)


def extract_fiscal_year(question):

    matches = re.findall(
        FISCAL_PATTERN,
        question,
        flags=re.IGNORECASE,
    )

    if len(matches) > 1:
        raise ValueError(
            "Specify exactly one fiscal year"
        )

    fiscal_year = (
        int(matches[0])
        if matches else None
    )

    remaining = re.sub(
        FISCAL_PATTERN,
        "",
        question,
        flags=re.IGNORECASE,
    )

    return fiscal_year, remaining


class RiskTemporalResolver:

    def __init__(self):

        self.market_resolver = (
            MarketTemporalResolver()
        )

    def resolve(self, question, as_of):

        if re.search(
            r"\b(as of|information cutoff|cutoff)\b",
            question,
            flags=re.IGNORECASE,
        ):
            raise ValueError(
                "Use the trusted context to set the cutoff"
            )

        if re.search(
            r"\b(Q[1-4]|quarter|quarterly)\b",
            question,
            flags=re.IGNORECASE,
        ):
            raise ValueError(
                "Quarterly risk requests are unsupported"
            )

        year_range = re.findall(
            r"\b(20\d{2})\s*(?:to|through)\s*"
            r"(20\d{2})\b",
            question,
        )

        if year_range:

            if len(year_range) != 1:
                raise ValueError(
                    "Ambiguous calendar period"
                )

            years = re.findall(
                r"\b20\d{2}\b",
                question,
            )

            if len(years) != 2:
                raise ValueError(
                    "Conflicting calendar years"
                )

            if re.search(
                r"\b(last|past|trailing|ytd)\b",
                question,
                flags=re.IGNORECASE,
            ):
                raise ValueError(
                    "Conflicting temporal expressions"
                )

            first, last = map(
                int,
                year_range[0],
            )

            start = date(first, 1, 1)
            end = date(last, 12, 31)

            if not start <= end <= as_of:

                raise ValueError(
                    "Calendar period exceeds trusted cutoff"
                )

            return start, end

        result = self.market_resolver.resolve(
            question,
            as_of,
        )

        return result.start_date, result.end_date
