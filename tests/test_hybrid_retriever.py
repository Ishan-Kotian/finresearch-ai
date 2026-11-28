
import pytest

from rag.hybrid_retriever import (
    reciprocal_rank_fusion
)


def test_rrf_shared_document():

    scores = reciprocal_rank_fusion(

        dense_ids=["A", "B"],

        sparse_ids=["B", "C"]
    )

    assert list(scores)[0] == "B"


def test_rrf_exact_score():

    scores = reciprocal_rank_fusion(

        dense_ids=["A"],

        sparse_ids=["A"],

        k=60
    )

    assert scores["A"] == pytest.approx(
        2 / 61
    )


def test_rrf_empty_rankings():

    assert reciprocal_rank_fusion(
        [],
        []
    ) == {}


def test_rrf_single_ranking():

    scores = reciprocal_rank_fusion(
        ["A", "B"],
        []
    )

    assert list(scores) == ["A", "B"]


def test_rrf_dense_weight():

    scores = reciprocal_rank_fusion(

        ["A"],

        ["B"],

        dense_weight=2.0,

        sparse_weight=1.0
    )

    assert list(scores)[0] == "A"


def test_rrf_invalid_constant():

    with pytest.raises(ValueError):

        reciprocal_rank_fusion(
            ["A"],
            ["B"],
            k=0
        )


def test_rrf_negative_weight():

    with pytest.raises(ValueError):

        reciprocal_rank_fusion(
            ["A"],
            ["B"],
            dense_weight=-1
        )


def test_rrf_duplicate_ids():

    scores = reciprocal_rank_fusion(

        ["A", "A"],

        [],

        k=60
    )

    assert scores["A"] == pytest.approx(
        1 / 61
    )


def test_rrf_zero_weight():

    scores = reciprocal_rank_fusion(

        ["A"],

        ["B"],

        dense_weight=0,

        sparse_weight=1
    )

    assert list(scores) == ["B"]
