
import math

import pytest

from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    hit_rate_at_k,
    reciprocal_rank_at_k,
    average_precision_at_k,
    dcg,
    ndcg_at_k,
    judgment_coverage_at_k,
    evaluate_query,
    aggregate_metrics,
)


@pytest.fixture
def relevance():

    return {
        "a": 3,
        "b": 0,
        "c": 2,
        "d": 1,
        "e": 3,
        "f": 2,
    }


@pytest.fixture
def ranking():

    return [
        "a",
        "b",
        "c",
        "d",
        "e",
    ]


# ==========================================
# PRECISION TESTS
# ==========================================

def test_precision(ranking, relevance):

    assert precision_at_k(
        ranking, relevance, 5
    ) == pytest.approx(0.6)


def test_precision_short_ranking(relevance):

    assert precision_at_k(
        ["a"], relevance, 5
    ) == pytest.approx(0.2)


# ==========================================
# RECALL TESTS
# ==========================================

def test_recall(ranking, relevance):

    assert recall_at_k(
        ranking, relevance, 5
    ) == pytest.approx(0.75)


def test_perfect_recall(relevance):

    assert recall_at_k(
        ["a", "c", "e", "f"],
        relevance,
        4,
    ) == pytest.approx(1.0)


# ==========================================
# HIT RATE TESTS
# ==========================================

def test_hit_rate(relevance):

    assert hit_rate_at_k(
        ["b", "a"], relevance, 2
    ) == 1.0


def test_no_hit(relevance):

    assert hit_rate_at_k(
        ["b", "d"], relevance, 2
    ) == 0.0


# ==========================================
# RECIPROCAL RANK TESTS
# ==========================================

def test_reciprocal_rank(relevance):

    assert reciprocal_rank_at_k(
        ["b", "d", "a"],
        relevance,
        3,
    ) == pytest.approx(1 / 3)


def test_reciprocal_rank_no_match(relevance):

    assert reciprocal_rank_at_k(
        ["b", "d"],
        relevance,
        2,
    ) == 0.0


# ==========================================
# AVERAGE PRECISION TESTS
# ==========================================

def test_average_precision(ranking, relevance):

    expected = (
        1 / 1
        + 2 / 3
        + 3 / 5
    ) / 4

    assert average_precision_at_k(
        ranking,
        relevance,
        5,
    ) == pytest.approx(expected)


def test_perfect_average_precision(relevance):

    assert average_precision_at_k(
        ["a", "c", "e", "f"],
        relevance,
        4,
    ) == pytest.approx(1.0)


# ==========================================
# DCG AND NDCG TESTS
# ==========================================

def test_dcg():

    expected = (
        7 / math.log2(2)
        + 3 / math.log2(3)
        + 1 / math.log2(4)
    )

    assert dcg(
        [3, 2, 1]
    ) == pytest.approx(expected)


def test_perfect_ndcg(relevance):

    assert ndcg_at_k(
        ["a", "e", "c", "f", "d", "b"],
        relevance,
        6,
    ) == pytest.approx(1.0)


def test_ndcg_penalizes_bad_ranking(relevance):

    good = ndcg_at_k(
        ["a", "e", "c"],
        relevance,
        3,
    )

    bad = ndcg_at_k(
        ["b", "d", "a"],
        relevance,
        3,
    )

    assert good > bad


def test_ndcg_uses_graded_relevance():

    judgments = {
        "a": 3,
        "b": 1,
    }

    assert ndcg_at_k(
        ["a", "b"], judgments, 2
    ) > ndcg_at_k(
        ["b", "a"], judgments, 2
    )


# ==========================================
# EDGE CASES
# ==========================================

def test_empty_ranking(relevance):

    result = evaluate_query(
        [],
        relevance,
        k=5,
    )

    assert result.precision == 0
    assert result.recall == 0
    assert result.ndcg == 0


def test_no_relevant_documents():

    result = evaluate_query(
        ["a", "b"],
        {"a": 0, "b": 0},
        k=2,
    )

    assert result.recall == 0
    assert result.average_precision == 0
    assert result.ndcg == 0


def test_invalid_cutoff(relevance):

    with pytest.raises(ValueError):

        precision_at_k(
            ["a"], relevance, 0
        )


def test_invalid_relevance_grade():

    with pytest.raises(ValueError):

        evaluate_query(
            ["a"],
            {"a": 5},
            k=1,
        )


def test_duplicate_rankings(relevance):

    with pytest.raises(ValueError):

        evaluate_query(
            ["a", "a"],
            relevance,
            k=2,
        )


# ==========================================
# JUDGMENT COVERAGE
# ==========================================

def test_judgment_coverage(relevance):

    assert judgment_coverage_at_k(
        ["a", "unknown"],
        relevance,
        2,
    ) == pytest.approx(0.5)


def test_unjudged_passage_rejected(relevance):

    with pytest.raises(ValueError):

        evaluate_query(
            ["a", "unknown"],
            relevance,
            k=2,
        )


def test_unjudged_passage_allowed(relevance):

    result = evaluate_query(
        ["a", "unknown"],
        relevance,
        k=2,
        require_complete_judgments=False,
    )

    assert result.precision == 0.5
    assert result.judgment_coverage == 0.5


# ==========================================
# AGGREGATION TESTS
# ==========================================

def test_aggregate_metrics():

    first = evaluate_query(
        ["a"],
        {"a": 3},
        k=1,
    )

    second = evaluate_query(
        ["b"],
        {"a": 3, "b": 0},
        k=1,
    )

    report = aggregate_metrics(
        [first, second]
    )

    assert report["total_queries"] == 2
    assert report["precision"] == 0.5
    assert report["recall"] == 0.5
    assert report["mrr"] == 0.5
    assert report["map"] == 0.5
    assert report["ndcg"] == 0.5


def test_empty_aggregation():

    with pytest.raises(ValueError):

        aggregate_metrics([])


def test_mixed_cutoff_aggregation():

    first = evaluate_query(
        ["a"],
        {"a": 3},
        k=1,
    )

    second = evaluate_query(
        ["a"],
        {"a": 3},
        k=5,
    )

    with pytest.raises(ValueError):

        aggregate_metrics(
            [first, second]
        )


def test_custom_relevance_threshold():

    result = evaluate_query(
        ["a"],
        {"a": 1},
        k=1,
        threshold=1,
    )

    assert result.precision == 1.0
    assert result.recall == 1.0
