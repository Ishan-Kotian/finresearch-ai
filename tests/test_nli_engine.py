import pytest

from verification.nli_engine import (
    resolve_label_mapping,
    validate_pairs,
)


def test_label_mapping():

    mapping = resolve_label_mapping({
        0: "contradiction",
        1: "entailment",
        2: "neutral",
    })

    assert mapping["entailment"] == 1


def test_alternative_mapping():

    mapping = resolve_label_mapping({
        0: "neutral",
        1: "contradiction",
        2: "entailment",
    })

    assert mapping["entailment"] == 2


def test_uppercase_labels():

    mapping = resolve_label_mapping({
        0: "NEUTRAL",
        1: "CONTRADICTION",
        2: "ENTAILMENT",
    })

    assert mapping["neutral"] == 0


def test_invalid_mapping():

    with pytest.raises(ValueError):

        resolve_label_mapping({
            0: "LABEL_0",
            1: "LABEL_1",
            2: "LABEL_2",
        })


def test_valid_pairs():

    validate_pairs([
        ("Revenue increased.", "Revenue grew.")
    ])


def test_empty_pairs():

    validate_pairs([])


def test_empty_premise():

    with pytest.raises(ValueError):

        validate_pairs([
            ("", "Revenue increased.")
        ])


def test_empty_hypothesis():

    with pytest.raises(ValueError):

        validate_pairs([
            ("Revenue increased.", "")
        ])


def test_invalid_premise_type():

    with pytest.raises(TypeError):

        validate_pairs([
            (123, "Revenue increased.")
        ])


def test_invalid_hypothesis_type():

    with pytest.raises(TypeError):

        validate_pairs([
            ("Revenue increased.", 123)
        ])
