import pandas as pd
import pytest

from evaluation.evaluate_retrieval import (
    METHODS,
    validate_data,
    select_completed_queries,
    build_qrels,
    get_ranked_ids,
    evaluate_methods,
    evaluate_candidate_recall,
)


@pytest.fixture
def dataset():

    pool = pd.DataFrame({

        "query_id": ["q1", "q1", "q1"],

        "chunk_id": ["a", "b", "c"],

        "ticker": ["NVDA"] * 3,

        "split": ["development"] * 3,
    })

    labels = pool.copy()

    labels["relevance"] = [3, 0, 2]

    rankings = []

    for method in METHODS + ["hybrid_candidates"]:

        order = (
            ["a", "c", "b"]
            if method == "reranked"
            else ["a", "b", "c"]
        )

        for rank, chunk_id in enumerate(
            order,
            start=1,
        ):

            rankings.append({

                "query_id": "q1",

                "method": method,

                "chunk_id": chunk_id,

                "rank": rank,
            })

    return (
        pool,
        labels,
        pd.DataFrame(rankings),
    )


def test_valid_dataset(dataset):

    pool, labels, rankings = dataset

    result = validate_data(
        pool, labels, rankings
    )

    assert len(result) == 3


def test_duplicate_labels(dataset):

    pool, labels, rankings = dataset

    labels = pd.concat(
        [labels, labels.iloc[[0]]]
    )

    with pytest.raises(ValueError):

        validate_data(
            pool, labels, rankings
        )


def test_invalid_grade(dataset):

    pool, labels, rankings = dataset

    labels.loc[0, "relevance"] = 7

    with pytest.raises(ValueError):

        validate_data(
            pool, labels, rankings
        )


def test_missing_label_record(dataset):

    pool, labels, rankings = dataset

    with pytest.raises(ValueError):

        validate_data(
            pool,
            labels.iloc[:2],
            rankings,
        )


def test_completed_query(dataset):

    _, labels, _ = dataset

    assert select_completed_queries(
        labels
    ) == ["q1"]


def test_incomplete_query(dataset):

    _, labels, _ = dataset

    labels.loc[0, "relevance"] = None

    assert select_completed_queries(
        labels
    ) == []


def test_build_qrels(dataset):

    _, labels, _ = dataset

    assert build_qrels(
        labels, "q1"
    ) == {
        "a": 3,
        "b": 0,
        "c": 2,
    }


def test_incomplete_qrels_rejected(dataset):

    _, labels, _ = dataset

    labels.loc[0, "relevance"] = None

    with pytest.raises(ValueError):

        build_qrels(labels, "q1")


def test_rank_order(dataset):

    _, _, rankings = dataset

    assert get_ranked_ids(
        rankings,
        "q1",
        "reranked",
    ) == ["a", "c", "b"]


def test_method_evaluation(dataset):

    _, labels, rankings = dataset

    details, summary = evaluate_methods(
        labels,
        rankings,
        ["q1"],
        k_values=[1, 2],
    )

    assert len(details) == 8
    assert len(summary) == 8


def test_reranker_improves_precision(dataset):

    _, labels, rankings = dataset

    _, summary = evaluate_methods(
        labels,
        rankings,
        ["q1"],
        k_values=[2],
    )

    scores = summary.set_index(
        "method"
    )["precision"]

    assert scores["reranked"] == 1.0
    assert scores["dense"] == 0.5


def test_candidate_recall(dataset):

    _, labels, rankings = dataset

    result = evaluate_candidate_recall(
        labels,
        rankings,
        ["q1"],
    )

    assert result.iloc[0][
        "pooled_candidate_recall"
    ] == 1.0

    assert result.iloc[0][
        "judgment_coverage"
    ] == 1.0
