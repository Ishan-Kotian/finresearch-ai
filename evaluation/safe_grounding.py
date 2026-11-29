import re

from evaluation.evidence_grounding import (
    ground_evidence_quote,
    EvidenceGroundingError,
)


SAFE_GROUNDING_VERSION = "2.0.0"


# Explicitly reviewed document extraction artifacts.
APPROVED_WORD_REPAIRS = {
    "i nvestment": "investment",
    "businesse s": "businesses",
}


def normalize_whitespace(text):

    return " ".join(text.split())


def apply_approved_repairs(text):

    result = normalize_whitespace(text)

    for original, corrected in (
        APPROVED_WORD_REPAIRS.items()
    ):

        pattern = (
            r"(?<!\w)"
            + re.escape(original)
            + r"(?!\w)"
        )

        result = re.sub(
            pattern,
            corrected,
            result,
        )

    return result


def extract_numeric_tokens(text):

    return re.findall(
        r"\d+(?:[.,]\d+)*",
        text,
    )


def safe_ground_evidence_quote(
    quote,
    passage,
):

    result = ground_evidence_quote(
        quote=quote,
        passage=passage,
    )

    if result.method in {
        "empty",
        "exact",
    }:

        return result

    original_numbers = extract_numeric_tokens(
        result.grounded_quote
    )

    generated_numbers = extract_numeric_tokens(
        quote
    )

    if original_numbers != generated_numbers:

        raise EvidenceGroundingError(
            "Financial numeric token mismatch"
        )

    if result.method == "normalized_whitespace":

        if normalize_whitespace(
            result.grounded_quote
        ) != normalize_whitespace(quote):

            raise EvidenceGroundingError(
                "Whitespace normalization mismatch"
            )

        return result

    if result.method == "whitespace_insensitive":

        repaired_source = apply_approved_repairs(
            result.grounded_quote
        )

        normalized_quote = normalize_whitespace(
            quote
        )

        if repaired_source != normalized_quote:

            raise EvidenceGroundingError(
                "Unapproved word-boundary change"
            )

        return result

    raise EvidenceGroundingError(
        "Unsupported grounding method"
    )
