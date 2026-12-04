import pytest

from pydantic import ValidationError

from evaluation.ai_annotation_schemas import (
    AIAnnotation,
)

from evaluation.ai_annotator import (
    input_hash,
    validate_annotation,
    append_jsonl,
    load_jsonl,
)


def annotation(
    label="supported",
    quote="Revenue was $30 billion.",
):

    return AIAnnotation(
        label=label,
        reason="The evidence directly supports the claim.",
        evidence_quote=quote,
        confidence=0.95,
    )


def test_valid_annotation():

    result = annotation()

    validate_annotation(
        result,
        "Revenue was $30 billion.",
    )


def test_invalid_quote():

    with pytest.raises(ValueError):

        validate_annotation(
            annotation(quote="Fabricated quotation"),
            "Revenue was $30 billion.",
        )


def test_supported_requires_quote():

    with pytest.raises(ValueError):

        validate_annotation(
            annotation(quote=""),
            "Revenue was $30 billion.",
        )


def test_contradicted_requires_quote():

    with pytest.raises(ValueError):

        validate_annotation(
            annotation(
                label="contradicted",
                quote="",
            ),
            "Revenue was $30 billion.",
        )


def test_insufficient_allows_empty_quote():

    validate_annotation(
        annotation(
            label="insufficient_evidence",
            quote="",
        ),
        "Unrelated financial evidence.",
    )


def test_invalid_confidence():

    with pytest.raises(ValidationError):

        AIAnnotation(
            label="supported",
            reason="The financial amount matches.",
            confidence=1.5,
        )


def test_invalid_label():

    with pytest.raises(ValidationError):

        annotation(label="unknown")


def test_checkpoint_roundtrip(tmp_path):

    path = tmp_path / "checkpoint.jsonl"

    append_jsonl(
        path,
        {"example_id": "001"},
    )

    append_jsonl(
        path,
        {"example_id": "002"},
    )

    assert len(load_jsonl(path)) == 2


def test_missing_checkpoint(tmp_path):

    assert load_jsonl(
        tmp_path / "missing.jsonl"
    ) == []


def test_input_hash_integrity():

    example = {
        "claim": "Revenue increased.",
        "evidence_text": "Revenue increased by 20%.",
        "ticker": "NVDA",
        "source_url": "https://www.sec.gov",
    }

    original = input_hash(example)

    example["claim"] = "Revenue decreased."

    assert input_hash(example) != original
