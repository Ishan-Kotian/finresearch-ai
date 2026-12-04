from verification.numeric_extractor import (
    extract_numeric_facts,
)

from verification.numeric_schemas import NumericKind


NORMALIZER_VERSION = "1.0.0"


def format_decimal(value):

    formatted = format(value, "f")

    if "." in formatted:

        formatted = formatted.rstrip("0").rstrip(".")

    return formatted or "0"


def canonical_numeric_text(fact):

    value = format_decimal(fact.value)

    if fact.kind == NumericKind.MONEY:

        return f"{fact.currency} {value}"

    if fact.kind == NumericKind.PERCENT:

        return f"{value} percent"

    if fact.kind == NumericKind.PERCENTAGE_POINT:

        return f"{value} percentage points"

    if fact.kind == NumericKind.FISCAL_YEAR:

        return f"fiscal year {value}"

    if fact.kind == NumericKind.QUARTER:

        return f"Q{value}"

    return fact.raw_text


def normalize_financial_text(text):

    facts = extract_numeric_facts(text)

    normalized = text

    # Replace from right to left so earlier
    # character offsets remain valid.

    for fact in reversed(facts):

        replacement = canonical_numeric_text(fact)

        normalized = (
            normalized[:fact.start]
            + replacement
            + normalized[fact.end:]
        )

    return normalized
