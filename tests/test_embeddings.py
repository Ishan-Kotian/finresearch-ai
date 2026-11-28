import numpy as np
import pytest

from rag.embeddings import (
    FinancialEmbeddingEngine,
    detect_device,
)


def test_device_detection():

    assert detect_device() in [
        "cpu",
        "mps",
        "cuda"
    ]


def test_identical_vector_similarity():

    vector = np.array(
        [1.0, 2.0, 3.0]
    )

    similarity = (
        FinancialEmbeddingEngine
        .cosine_similarity(vector, vector)
    )

    assert similarity == pytest.approx(
        1.0,
        abs=1e-6
    )


def test_orthogonal_vector_similarity():

    vector_a = np.array(
        [1.0, 0.0]
    )

    vector_b = np.array(
        [0.0, 1.0]
    )

    similarity = (
        FinancialEmbeddingEngine
        .cosine_similarity(vector_a, vector_b)
    )

    assert similarity == pytest.approx(
        0.0,
        abs=1e-6
    )


def test_opposite_vector_similarity():

    vector_a = np.array(
        [1.0, 0.0]
    )

    vector_b = np.array(
        [-1.0, 0.0]
    )

    similarity = (
        FinancialEmbeddingEngine
        .cosine_similarity(vector_a, vector_b)
    )

    assert similarity == pytest.approx(
        -1.0,
        abs=1e-6
    )


def test_zero_vector_rejected():

    with pytest.raises(ValueError):

        FinancialEmbeddingEngine.cosine_similarity(
            np.array([0.0, 0.0]),
            np.array([1.0, 0.0])
        )