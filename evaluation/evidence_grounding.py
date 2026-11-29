from typing import Literal

from pydantic import BaseModel, Field


GROUNDING_VERSION = "1.0.0"


class GroundedEvidence(BaseModel):

    original_quote: str

    grounded_quote: str

    method: Literal[
        "empty",
        "exact",
        "normalized_whitespace",
        "whitespace_insensitive",
    ]

    start_offset: int = Field(ge=0)

    end_offset: int = Field(ge=0)

    corrected: bool


class EvidenceGroundingError(ValueError):

    pass


def normalize_with_offsets(
    text: str,
    remove_whitespace: bool = False,
):

    characters = []
    offsets = []

    for index, character in enumerate(text):

        if character.isspace():

            if remove_whitespace:
                continue

            if (
                not characters
                or characters[-1] == " "
            ):
                continue

            characters.append(" ")
            offsets.append(index)

        else:

            characters.append(character)
            offsets.append(index)

    if characters and characters[-1] == " ":

        characters.pop()
        offsets.pop()

    return "".join(characters), offsets


def find_all_matches(text, query):

    if not query:
        return []

    matches = []

    start = 0

    while True:

        position = text.find(query, start)

        if position == -1:
            break

        matches.append(position)

        start = position + 1

    return matches


def align_normalized_quote(
    quote,
    passage,
    remove_whitespace=False,
):

    normalized_passage, offsets = (
        normalize_with_offsets(
            passage,
            remove_whitespace=remove_whitespace,
        )
    )

    normalized_quote, _ = (
        normalize_with_offsets(
            quote,
            remove_whitespace=remove_whitespace,
        )
    )

    if not normalized_quote:
        return None

    matches = find_all_matches(
        normalized_passage,
        normalized_quote,
    )

    valid_spans = []

    for position in matches:

        start = offsets[position]

        end = offsets[
            position + len(normalized_quote) - 1
        ] + 1

        # Prevent matching inside a larger word.
        if (
            start > 0
            and passage[start - 1].isalnum()
            and passage[start].isalnum()
        ):
            continue

        if (
            end < len(passage)
            and passage[end - 1].isalnum()
            and passage[end].isalnum()
        ):
            continue

        valid_spans.append((start, end))

    if not valid_spans:
        return None

    if len(valid_spans) > 1:

        raise EvidenceGroundingError(
            "Ambiguous normalized quotation"
        )

    start, end = valid_spans[0]

    return start, end


def ground_evidence_quote(
    quote: str,
    passage: str,
):

    if not passage.strip():

        raise EvidenceGroundingError(
            "Source passage cannot be empty"
        )

    if not quote:

        return GroundedEvidence(
            original_quote=quote,
            grounded_quote="",
            method="empty",
            start_offset=0,
            end_offset=0,
            corrected=False,
        )

    if not quote.strip():

        raise EvidenceGroundingError(
            "Whitespace-only quotation"
        )

    # Level 0: exact matching.

    exact_matches = find_all_matches(
        passage,
        quote,
    )

    if len(exact_matches) == 1:

        start = exact_matches[0]

        return GroundedEvidence(
            original_quote=quote,
            grounded_quote=quote,
            method="exact",
            start_offset=start,
            end_offset=start + len(quote),
            corrected=False,
        )

    if len(exact_matches) > 1:

        raise EvidenceGroundingError(
            "Ambiguous exact quotation"
        )

    # Level 1 and Level 2.

    strategies = [
        ("normalized_whitespace", False),
        ("whitespace_insensitive", True),
    ]

    for method, remove_whitespace in strategies:

        span = align_normalized_quote(
            quote,
            passage,
            remove_whitespace=remove_whitespace,
        )

        if span is None:
            continue

        start, end = span

        grounded_quote = passage[start:end]

        normalized_source, _ = (
            normalize_with_offsets(
                grounded_quote,
                remove_whitespace=True,
            )
        )

        normalized_generated, _ = (
            normalize_with_offsets(
                quote,
                remove_whitespace=True,
            )
        )

        if normalized_source != normalized_generated:

            raise EvidenceGroundingError(
                "Non-whitespace content mismatch"
            )

        return GroundedEvidence(
            original_quote=quote,
            grounded_quote=grounded_quote,
            method=method,
            start_offset=start,
            end_offset=end,
            corrected=grounded_quote != quote,
        )

    raise EvidenceGroundingError(
        "Unable to align quotation to source"
    )
