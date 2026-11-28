import pytest

from rag.adaptive_chunker import (
    generate_child_chunk_id,
    split_model_text,
)


class MockTokenizer:

    is_fast = True

    def __call__(self, text, **kwargs):

        return {
            "offset_mapping": [
                (i, i + 1)
                for i in range(len(text))
            ]
        }


def test_deterministic_child_id():

    first = generate_child_chunk_id(
        "parent123",
        0,
        "Financial data"
    )

    second = generate_child_chunk_id(
        "parent123",
        0,
        "Financial data"
    )

    assert first == second


def test_different_child_ids():

    first = generate_child_chunk_id(
        "parent123",
        0,
        "Financial data"
    )

    second = generate_child_chunk_id(
        "parent123",
        1,
        "Financial data"
    )

    assert first != second


def test_adaptive_text_splitting():

    tokenizer = MockTokenizer()

    chunks = split_model_text(
        "abcdefghij",
        tokenizer,
        chunk_size=6,
        overlap=2
    )

    assert chunks == [
        "abcdef",
        "efghij"
    ]


def test_empty_adaptive_text():

    assert split_model_text(
        "",
        MockTokenizer()
    ) == []


def test_invalid_overlap():

    with pytest.raises(ValueError):

        split_model_text(
            "Financial data",
            MockTokenizer(),
            chunk_size=5,
            overlap=5
        )


def test_invalid_chunk_size():

    with pytest.raises(ValueError):

        split_model_text(
            "Financial data",
            MockTokenizer(),
            chunk_size=0
        )


def test_short_text_preserved():

    text = "Financial data"

    chunks = split_model_text(
        text,
        MockTokenizer(),
        chunk_size=20,
        overlap=5
    )

    assert chunks == [text]