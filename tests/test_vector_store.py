
import numpy as np
import pandas as pd
import pytest

from rag.vector_store import FinancialVectorStore


@pytest.fixture
def sample_vectors():

    return np.array(

        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],

        dtype=np.float32
    )


@pytest.fixture
def sample_metadata():

    return pd.DataFrame({

        "chunk_id": [
            "chunk_1",
            "chunk_2",
            "chunk_3"
        ],

        "ticker": [
            "NVDA",
            "AAPL",
            "MSFT"
        ],

        "text": [
            "GPU demand",
            "iPhone sales",
            "Cloud revenue"
        ],
    })


def test_index_creation(
    sample_vectors,
    sample_metadata
):

    store = FinancialVectorStore(
        dimension=3
    )

    store.build(
        sample_vectors,
        sample_metadata
    )

    assert store.index.ntotal == 3


def test_semantic_search(
    sample_vectors,
    sample_metadata
):

    store = FinancialVectorStore(
        dimension=3
    )

    store.build(
        sample_vectors,
        sample_metadata
    )

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=1
    )

    assert results.iloc[0]["ticker"] == "NVDA"

    assert results.iloc[0][
        "similarity_score"
    ] == pytest.approx(1.0)


def test_invalid_dimensions():

    store = FinancialVectorStore(
        dimension=3
    )

    with pytest.raises(ValueError):

        store.validate_vectors(
            np.array([[1.0, 0.0]])
        )


def test_non_normalized_vectors():

    store = FinancialVectorStore(
        dimension=3
    )

    with pytest.raises(ValueError):

        store.validate_vectors(
            np.array([[5.0, 0.0, 0.0]])
        )


def test_duplicate_chunk_ids(
    sample_vectors,
    sample_metadata
):

    store = FinancialVectorStore(
        dimension=3
    )

    sample_metadata["chunk_id"] = [
        "duplicate",
        "duplicate",
        "chunk_3"
    ]

    with pytest.raises(ValueError):

        store.build(
            sample_vectors,
            sample_metadata
        )


def test_metadata_count_mismatch(
    sample_vectors,
    sample_metadata
):

    store = FinancialVectorStore(
        dimension=3
    )

    with pytest.raises(ValueError):

        store.build(
            sample_vectors,
            sample_metadata.head(2)
        )


def test_index_persistence(
    sample_vectors,
    sample_metadata,
    tmp_path
):

    store = FinancialVectorStore(
        dimension=3
    )

    store.build(
        sample_vectors,
        sample_metadata
    )

    index_path = tmp_path / "test.faiss"

    metadata_path = (
        tmp_path / "metadata.parquet"
    )

    store.save(
        index_path,
        metadata_path
    )

    loaded = FinancialVectorStore.load(
        index_path,
        metadata_path
    )

    assert loaded.index.ntotal == 3

    results = loaded.search(
        np.array([0.0, 1.0, 0.0]),
        top_k=1
    )

    assert results.iloc[0]["ticker"] == "AAPL"


def test_empty_index_search():

    store = FinancialVectorStore(
        dimension=3
    )

    with pytest.raises(ValueError):

        store.search(
            np.array([1.0, 0.0, 0.0])
        )


def test_top_k_exceeds_index_size(
    sample_vectors,
    sample_metadata
):

    store = FinancialVectorStore(
        dimension=3
    )

    store.build(
        sample_vectors,
        sample_metadata
    )

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=100
    )

    assert len(results) == 3
