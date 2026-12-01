import re
import hashlib

from pydantic import BaseModel, Field


SPAN_VERSION = "1.0.0"
DEFAULT_MAX_SPAN_CHARS = 600


class EvidenceSpan(BaseModel):

    span_id: str

    start_offset: int = Field(ge=0)

    end_offset: int = Field(gt=0)

    text: str = Field(min_length=1)

    sha256: str


def hash_text(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def split_long_range(
    text,
    start,
    end,
    max_chars,
):

    ranges = []

    cursor = start

    while cursor < end:

        stop = min(
            cursor + max_chars,
            end,
        )

        if stop < end:

            whitespace = [
                match.start()
                for match in re.finditer(
                    r"\s+",
                    text[cursor:stop],
                )
            ]

            if whitespace:

                candidate = (
                    cursor + whitespace[-1]
                )

                if candidate > cursor:

                    stop = candidate

        ranges.append(
            (cursor, stop)
        )

        cursor = stop

    return ranges


def build_evidence_spans(
    passage,
    max_chars=DEFAULT_MAX_SPAN_CHARS,
):

    if not isinstance(passage, str):

        raise TypeError(
            "Passage must be a string"
        )

    if not passage.strip():

        raise ValueError(
            "Passage cannot be empty"
        )

    if max_chars < 32:

        raise ValueError(
            "max_chars must be at least 32"
        )

    boundaries = [0]

    pattern = (
        r"\n+|"
        r"(?<=[.!?])\s+(?=[A-Z])"
    )

    for match in re.finditer(
        pattern,
        passage,
    ):

        boundaries.append(
            match.end()
        )

    boundaries.append(
        len(passage)
    )

    ranges = []

    for start, end in zip(
        boundaries,
        boundaries[1:],
    ):

        ranges.extend(
            split_long_range(
                passage,
                start,
                end,
                max_chars,
            )
        )

    spans = []

    for start, end in ranges:

        while (
            start < end
            and passage[start].isspace()
        ):

            start += 1

        while (
            end > start
            and passage[end - 1].isspace()
        ):

            end -= 1

        if start == end:

            continue

        original_text = passage[start:end]

        span = EvidenceSpan(
            span_id=f"S{len(spans) + 1:03d}",
            start_offset=start,
            end_offset=end,
            text=original_text,
            sha256=hash_text(original_text),
        )

        spans.append(span)

    validate_span_registry(
        passage,
        spans,
    )

    return spans


def validate_span_registry(
    passage,
    spans,
):

    if not spans:

        raise ValueError(
            "Empty span registry"
        )

    seen = set()

    previous_end = 0

    for span in spans:

        if span.span_id in seen:

            raise ValueError(
                "Duplicate span ID"
            )

        if not (
            0 <= span.start_offset
            < span.end_offset
            <= len(passage)
        ):

            raise ValueError(
                "Invalid span offsets"
            )

        if span.start_offset < previous_end:

            raise ValueError(
                "Overlapping evidence spans"
            )

        source_text = passage[
            span.start_offset:
            span.end_offset
        ]

        if source_text != span.text:

            raise ValueError(
                "Source text mismatch"
            )

        if hash_text(source_text) != span.sha256:

            raise ValueError(
                "Span checksum mismatch"
            )

        gap = passage[
            previous_end:
            span.start_offset
        ]

        if gap.strip():

            raise ValueError(
                "Missing source content"
            )

        previous_end = span.end_offset

        seen.add(span.span_id)

    if passage[previous_end:].strip():

        raise ValueError(
            "Missing trailing content"
        )

    return True


def resolve_evidence_ids(
    passage,
    spans,
    evidence_ids,
):

    validate_span_registry(
        passage,
        spans,
    )

    if len(evidence_ids) != len(
        set(evidence_ids)
    ):

        raise ValueError(
            "Duplicate selected evidence IDs"
        )

    lookup = {
        span.span_id: span
        for span in spans
    }

    selected = []

    for span_id in evidence_ids:

        if span_id not in lookup:

            raise ValueError(
                f"Unknown evidence ID: {span_id}"
            )

        selected.append(
            lookup[span_id]
        )

    return sorted(
        selected,
        key=lambda span: span.start_offset,
    )
