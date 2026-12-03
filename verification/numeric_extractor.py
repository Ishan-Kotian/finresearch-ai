import re

from decimal import Decimal

from verification.numeric_schemas import (
    NumericFact,
    NumericKind,
)


SCALES = {
    "": Decimal("1"),
    "thousand": Decimal("1000"),
    "million": Decimal("1000000"),
    "billion": Decimal("1000000000"),
    "trillion": Decimal("1000000000000"),
    "k": Decimal("1000"),
    "m": Decimal("1000000"),
    "bn": Decimal("1000000000"),
    "tn": Decimal("1000000000000"),
}


CURRENCIES = {
    "$": "USD",
    "US$": "USD",
    "USD": "USD",
    "€": "EUR",
    "EUR": "EUR",
    "£": "GBP",
    "GBP": "GBP",
    "JPY": "JPY",
    "₹": "INR",
    "INR": "INR",
}


NUMBER = (
    r"[+-]?"
    r"(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d+)?"
)

SCALE = (
    r"thousand|million|billion|trillion"
    r"|bn|tn|k|m"
)

CURRENCY = (
    r"US\$|USD|EUR|GBP|JPY|INR"
    r"|\$|€|£|₹"
)


MONEY_PATTERN = re.compile(
    rf"(?<!\w)"
    rf"(?P<sign>[+-]?)"
    rf"(?P<currency>{CURRENCY})\s*"
    rf"(?P<number>{NUMBER})"
    rf"(?:\s*(?P<scale>{SCALE}))?"
    rf"(?!\w|[.,]\d)",
    re.IGNORECASE,
)


PERCENT_PATTERN = re.compile(
    rf"(?<![\w.,])"
    rf"(?P<number>{NUMBER})"
    rf"\s*"
    rf"(?P<unit>"
    rf"percentage points?|"
    rf"basis points?|bps|"
    rf"percent|%"
    rf")"
    rf"(?!\w)",
    re.IGNORECASE,
)


FISCAL_YEAR_PATTERN = re.compile(
    r"\b(?:FY\s*|fiscal\s+(?:year\s+)?)"
    r"(?P<year>20\d{2}|\d{2})\b",
    re.IGNORECASE,
)


QUARTER_PATTERN = re.compile(
    r"\b(?:"
    r"Q\s*(?P<digit>[1-4])"
    r"|"
    r"(?P<word>first|second|third|fourth)"
    r"\s+quarter"
    r")\b",
    re.IGNORECASE,
)


YEAR_PATTERN = re.compile(
    r"(?<![\w.,])20\d{2}(?![\w.,])"
)


SCALED_PATTERN = re.compile(
    rf"(?<![\w.,])"
    rf"(?P<number>{NUMBER})"
    rf"\s*(?P<scale>{SCALE})"
    rf"(?!\w)",
    re.IGNORECASE,
)


PLAIN_NUMBER_PATTERN = re.compile(
    rf"(?<![\w.,])"
    rf"{NUMBER}"
    rf"(?!\w|[.,]\d)"
)


QUARTER_WORDS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
}


def parse_decimal(text):

    return Decimal(
        text.replace(",", "")
    )


def normalize_scaled_value(
    number,
    scale=None,
):

    value = parse_decimal(number)

    multiplier = SCALES[
        (scale or "").lower()
    ]

    return value * multiplier


def extract_numeric_facts(text):

    if not isinstance(text, str):

        raise TypeError(
            "Input must be a string"
        )

    facts = []

    occupied = []

    def add_fact(
        match,
        kind,
        value,
        currency=None,
    ):

        start, end = match.span()

        if any(
            start < old_end
            and end > old_start
            for old_start, old_end
            in occupied
        ):

            return

        facts.append(
            NumericFact(
                raw_text=match.group(),
                kind=kind,
                value=value,
                currency=currency,
                start=start,
                end=end,
            )
        )

        occupied.append(
            (start, end)
        )

    # Currency amounts.

    for match in MONEY_PATTERN.finditer(text):

        value = normalize_scaled_value(
            match.group("number"),
            match.group("scale"),
        )

        if match.group("sign") == "-":

            value = -value

        currency = CURRENCIES[
            match.group("currency").upper()
        ]

        add_fact(
            match,
            NumericKind.MONEY,
            value,
            currency,
        )

    # Percentages and basis points.

    for match in PERCENT_PATTERN.finditer(text):

        value = parse_decimal(
            match.group("number")
        )

        unit = match.group("unit").lower()

        if unit in {
            "bps",
            "basis point",
            "basis points",
        }:

            value /= Decimal("100")

            kind = NumericKind.PERCENTAGE_POINT

        elif unit.startswith(
            "percentage point"
        ):

            kind = NumericKind.PERCENTAGE_POINT

        else:

            kind = NumericKind.PERCENT

        add_fact(
            match,
            kind,
            value,
        )

    # Explicit fiscal years.

    for match in FISCAL_YEAR_PATTERN.finditer(text):

        year = int(
            match.group("year")
        )

        if year < 100:

            year += 2000

        add_fact(
            match,
            NumericKind.FISCAL_YEAR,
            Decimal(year),
        )

    # Fiscal or calendar quarters.
    # Calendar/fiscal distinction is not inferred.

    for match in QUARTER_PATTERN.finditer(text):

        digit = match.group("digit")

        quarter = (
            int(digit)
            if digit
            else QUARTER_WORDS[
                match.group("word").lower()
            ]
        )

        add_fact(
            match,
            NumericKind.QUARTER,
            Decimal(quarter),
        )

    # Scaled quantities without currencies.

    for match in SCALED_PATTERN.finditer(text):

        value = normalize_scaled_value(
            match.group("number"),
            match.group("scale"),
        )

        add_fact(
            match,
            NumericKind.NUMBER,
            value,
        )

    # Standalone years.

    for match in YEAR_PATTERN.finditer(text):

        add_fact(
            match,
            NumericKind.YEAR,
            parse_decimal(match.group()),
        )

    # Remaining numeric quantities.

    for match in PLAIN_NUMBER_PATTERN.finditer(text):

        add_fact(
            match,
            NumericKind.NUMBER,
            parse_decimal(match.group()),
        )

    return sorted(
        facts,
        key=lambda fact: fact.start,
    )
