import pandas as pd
import pytest

from evaluation.development_leaderboard import (
    build_leaderboard,
    validate_inputs,
    verify_artifact,
    METHODS,
)

from evaluation.batch_judge import (
    calculate_hash,
)


def make_summary():

    return pd.DataFrame([
        {
            "method": method,
            "k": k,
            "ndcg": 0.5 + i * 0.1,
            "mrr": 0.6,
            "precision": 0.7,
            "recall": 0.4,
            "map": 0.5,
            "hit_rate": 0.9,
            "judgment_coverage": 1.0,
        }
        for i, method in enumerate(METHODS)
        for k in [1, 3, 5, 10]
    ])


def make_inputs():

    labels = pd.DataFrame([
        {
            "query_id": "AAPL-001",
            "chunk_id": f"chunk-{i}",
            "ticker": "AAPL",
            "split": "development",
            "relevance": i % 4,
            "label_source": "provisional_ai",
            "human_validated": False,
        }
        for i in range(10)
    ])

    pool = labels[
        ["query_id", "chunk_id", "ticker", "split"]
    ].copy()

    rankings = pd.DataFrame([
        {
            "query_id": "AAPL-001",
            "chunk_id": f"chunk-{i}",
            "ticker": "AAPL",
            "split": "development",
            "method": method,
            "rank": i + 1,
        }
        for method in METHODS + ["hybrid_candidates"]
        for i in range(
            20 if method == "hybrid_candidates" else 10
        )
    ])

    return labels, pool, rankings


def test_valid_inputs():

    assert validate_inputs(
        *make_inputs()
    )


def test_leaderboard_size():

    board = build_leaderboard(
        make_summary()
    )

    assert len(board) == 4


def test_primary_cutoff():

    board = build_leaderboard(
        make_summary()
    )

    assert board["k"].eq(5).all()


def test_ndcg_sorting():

    board = build_leaderboard(
        make_summary()
    )

    assert board["method"].iloc[0] == "reranked"

    assert board["ndcg"].is_monotonic_decreasing


def test_rank_sequence():

    board = build_leaderboard(
        make_summary()
    )

    assert board["leaderboard_rank"].tolist() == [
        1, 2, 3, 4
    ]


def test_missing_method():

    summary = make_summary()

    summary = summary[
        summary["method"] != "dense"
    ]

    with pytest.raises(ValueError):

        build_leaderboard(summary)


def test_duplicate_method():

    summary = make_summary()

    summary = pd.concat([
        summary,
        summary[summary["k"] == 5].iloc[:1],
    ])

    with pytest.raises(ValueError):

        build_leaderboard(summary)


def test_missing_label():

    labels, pool, rankings = make_inputs()

    with pytest.raises(ValueError):

        validate_inputs(
            labels.iloc[:-1],
            pool,
            rankings,
        )


def test_invalid_grade():

    labels, pool, rankings = make_inputs()

    labels.loc[0, "relevance"] = 4

    with pytest.raises(ValueError):

        validate_inputs(
            labels,
            pool,
            rankings,
        )


def test_test_split_rejected():

    labels, pool, rankings = make_inputs()

    labels.loc[0, "split"] = "test"

    with pytest.raises(ValueError):

        validate_inputs(
            labels,
            pool,
            rankings,
        )


def test_incomplete_ranking():

    labels, pool, rankings = make_inputs()

    with pytest.raises(ValueError):

        validate_inputs(
            labels,
            pool,
            rankings.iloc[:-1],
        )


def test_checksum_passes(tmp_path):

    path = tmp_path / "artifact.txt"

    path.write_text("Financial evidence")

    expected = calculate_hash(path)

    assert verify_artifact(
        path,
        expected,
    ) == expected


def test_checksum_mismatch(tmp_path):

    path = tmp_path / "artifact.txt"

    path.write_text("Modified evidence")

    with pytest.raises(ValueError):

        verify_artifact(
            path,
            "invalid-checksum",
        )
