import re

from dataclasses import dataclass

from verification.financial_metrics import PATTERNS

from verification.numeric_extractor import (
    extract_numeric_facts,
)

from verification.numeric_schemas import NumericKind

from verification.fact_schemas import (
    FinancialFact,
    FactExtractionResult,
    GrowthDirection,
)


FACT_EXTRACTOR_VERSION = "1.0.0"

MAX_BINDING_DISTANCE = 100


@dataclass(frozen=True)
class MetricMention:

    metric: str
    start: int
    end: int
    text: str


INCREASE_PATTERN = re.compile(
    r"\b(increased?|grew|grown|rose|"
    r"improved?|expanded?|higher|growth)\b",
    re.IGNORECASE,
)

DECREASE_PATTERN = re.compile(
    r"\b(decreased?|declined?|fell|"
    r"dropped?|contracted?|lower|reduced?)\b",
    re.IGNORECASE,
)

UNCHANGED_PATTERN = re.compile(
    r"\b(unchanged|flat|stable)\b",
    re.IGNORECASE,
)

COMPLEX_PATTERN = re.compile(
    r"\b(respectively|compared with|"
    r"compared to|versus|whereas|"
    r"between|ranging from|"
    r"from .{1,100} to)\b",
    re.IGNORECASE,
)

SENTENCE_BOUNDARY = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z])|\n+|;"
)

CLAUSE_BOUNDARY = re.compile(
    r",|\b(?:and|but|while|whereas)\b",
    re.IGNORECASE,
)


VALUE_KINDS = {
    NumericKind.MONEY,
    NumericKind.PERCENT,
    NumericKind.PERCENTAGE_POINT,
    NumericKind.NUMBER,
}


def extract_metric_mentions(text):

    mentions = []

    for metric, pattern in PATTERNS:

        for match in pattern.finditer(text):

            start, end = match.span()

            if any(
                start < existing.end
                and end > existing.start
                for existing in mentions
            ):
                continue

            mentions.append(
                MetricMention(
                    metric=metric,
                    start=start,
                    end=end,
                    text=match.group(),
                )
            )

    return sorted(
        mentions,
        key=lambda item: item.start,
    )


def detect_direction(text):

    increase = bool(
        INCREASE_PATTERN.search(text)
    )

    decrease = bool(
        DECREASE_PATTERN.search(text)
    )

    unchanged = bool(
        UNCHANGED_PATTERN.search(text)
    )

    if sum([increase, decrease, unchanged]) != 1:

        return GrowthDirection.UNKNOWN

    if increase:
        return GrowthDirection.INCREASE

    if decrease:
        return GrowthDirection.DECREASE

    return GrowthDirection.UNCHANGED


def split_sentences(text):

    start = 0

    for match in SENTENCE_BOUNDARY.finditer(text):

        yield start, text[start:match.start()]

        start = match.end()

    if start < len(text):

        yield start, text[start:]


def get_unique_period(numbers, kind):

    values = {
        int(number.value)
        for number in numbers
        if number.kind == kind
    }

    if len(values) == 1:

        return next(iter(values))

    return None


def has_multiple_periods(numbers):

    years = {
        number.value
        for number in numbers
        if number.kind == NumericKind.FISCAL_YEAR
    }

    quarters = {
        number.value
        for number in numbers
        if number.kind == NumericKind.QUARTER
    }

    return len(years) > 1 or len(quarters) > 1


def bind_metric(number, mentions, sentence):

    candidates = [
        mention
        for mention in mentions
        if mention.end <= number.start
    ]

    if not candidates:
        return None

    nearest = candidates[-1]

    gap = sentence[
        nearest.end:number.start
    ]

    if len(gap) > MAX_BINDING_DISTANCE:
        return None

    if CLAUSE_BOUNDARY.search(gap):
        return None

    return nearest


class FinancialFactExtractor:

    def extract(
        self,
        text,
        company=None,
        evidence_id=None,
    ):

        if not isinstance(text, str):

            raise TypeError(
                "Financial text must be a string"
            )

        result = FactExtractionResult()

        for offset, sentence in split_sentences(text):

            numbers = extract_numeric_facts(
                sentence
            )

            values = [
                number
                for number in numbers
                if number.kind in VALUE_KINDS
            ]

            if not values:
                continue

            mentions = extract_metric_mentions(
                sentence
            )

            if (
                COMPLEX_PATTERN.search(sentence)
                or has_multiple_periods(numbers)
            ):

                result.unresolved_values.extend(
                    number.raw_text
                    for number in values
                )

                result.warnings.append(
                    "Complex financial relationship "
                    "requires additional parsing."
                )

                continue

            fiscal_year = get_unique_period(
                numbers,
                NumericKind.FISCAL_YEAR,
            )

            quarter = get_unique_period(
                numbers,
                NumericKind.QUARTER,
            )

            # Avoid assigning a period to multiple
            # metric-value relationships automatically.

            if len(values) > 1 and (
                fiscal_year is not None
                or quarter is not None
            ):

                result.unresolved_values.extend(
                    number.raw_text
                    for number in values
                )

                result.warnings.append(
                    "Reporting period scope is ambiguous."
                )

                continue

            for number in values:

                mention = bind_metric(
                    number,
                    mentions,
                    sentence,
                )

                if mention is None:

                    result.unresolved_values.append(
                        number.raw_text
                    )

                    continue

                relationship = sentence[
                    mention.start:number.end
                ]

                direction = detect_direction(
                    relationship
                )

                result.facts.append(
                    FinancialFact(

                        metric=mention.metric,

                        value=number.value,

                        numeric_kind=number.kind,

                        currency=number.currency,

                        company=company,

                        fiscal_year=fiscal_year,

                        quarter=quarter,

                        direction=direction,

                        evidence_id=evidence_id,

                        raw_text=relationship,

                        start=offset + mention.start,

                        end=offset + number.end,
                    )
                )

        return result
