import pytest

from evaluation.evidence_spans import (
    build_evidence_spans,
    validate_span_registry,
    resolve_evidence_ids,
    hash_text,
)


PASSAGE = (
    "Revenue increased by 15%. "
    "Demand increased during 2025. "
    "Operating income was $12.5 billion."
)


def test_sentence_segmentation():

    spans = build_evidence_spans(PASSAGE)

    assert len(spans) == 3


def test_unique_ids():

    spans = build_evidence_spans(PASSAGE)

    assert [s.span_id for s in spans] == [
        "S001",
        "S002",
        "S003",
    ]


def test_exact_source_offsets():

    spans = build_evidence_spans(PASSAGE)

    for span in spans:

        assert span.text == PASSAGE[
            span.start_offset:
            span.end_offset
        ]


def test_financial_values_preserved():

    spans = build_evidence_spans(PASSAGE)

    assert "$12.5 billion" in spans[2].text


def test_checksum():

    spans = build_evidence_spans(PASSAGE)

    assert spans[0].sha256 == hash_text(
        spans[0].text
    )


def test_newline_segmentation():

    spans = build_evidence_spans(
        "Revenue: $100\nIncome: $20"
    )

    assert len(spans) == 2


def test_repeated_text():

    spans = build_evidence_spans(
        "Revenue increased.\nRevenue increased."
    )

    assert spans[0].text == spans[1].text

    assert spans[0].span_id != spans[1].span_id

    assert (
        spans[0].start_offset
        != spans[1].start_offset
    )


def test_empty_passage():

    with pytest.raises(ValueError):

        build_evidence_spans("   ")


def test_invalid_passage_type():

    with pytest.raises(TypeError):

        build_evidence_spans(None)


def test_invalid_max_chars():

    with pytest.raises(ValueError):

        build_evidence_spans(
            PASSAGE,
            max_chars=10,
        )


def test_long_passage():

    passage = "Financial revenue " * 100

    spans = build_evidence_spans(
        passage,
        max_chars=100,
    )

    assert all(
        len(span.text) <= 100
        for span in spans
    )

    assert validate_span_registry(
        passage,
        spans,
    )


def test_long_unbroken_text():

    passage = "A" * 1000

    spans = build_evidence_spans(
        passage,
        max_chars=100,
    )

    assert len(spans) == 10


def test_valid_selection():

    spans = build_evidence_spans(PASSAGE)

    selected = resolve_evidence_ids(
        PASSAGE,
        spans,
        ["S002"],
    )

    assert selected[0].text == (
        "Demand increased during 2025."
    )


def test_unknown_selection():

    spans = build_evidence_spans(PASSAGE)

    with pytest.raises(ValueError):

        resolve_evidence_ids(
            PASSAGE,
            spans,
            ["S999"],
        )


def test_duplicate_selection():

    spans = build_evidence_spans(PASSAGE)

    with pytest.raises(ValueError):

        resolve_evidence_ids(
            PASSAGE,
            spans,
            ["S001", "S001"],
        )


def test_source_order():

    spans = build_evidence_spans(PASSAGE)

    selected = resolve_evidence_ids(
        PASSAGE,
        spans,
        ["S003", "S001"],
    )

    assert selected[0].span_id == "S001"

    assert selected[1].span_id == "S003"


def test_empty_selection():

    spans = build_evidence_spans(PASSAGE)

    assert resolve_evidence_ids(
        PASSAGE,
        spans,
        [],
    ) == []


def test_tampered_text():

    spans = build_evidence_spans(PASSAGE)

    spans[0].text = "Revenue decreased."

    with pytest.raises(ValueError):

        validate_span_registry(
            PASSAGE,
            spans,
        )


def test_missing_content():

    spans = build_evidence_spans(PASSAGE)

    with pytest.raises(ValueError):

        validate_span_registry(
            PASSAGE,
            spans[1:],
        )


def test_tampered_checksum():

    spans = build_evidence_spans(PASSAGE)

    spans[0].sha256 = "invalid"

    with pytest.raises(ValueError):

        validate_span_registry(
            PASSAGE,
            spans,
        )
