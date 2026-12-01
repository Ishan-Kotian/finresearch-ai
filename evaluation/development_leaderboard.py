import json
import time

from datetime import datetime, timezone

import pandas as pd

from config.settings import (
    EVALUATION_DIR,
    EVALUATION_POOL_PATH,
    EVALUATION_RANKINGS_PATH,
    EVALUATION_MANIFEST_PATH,
)

from evaluation.batch_judge import (
    calculate_hash,
    write_json,
)

from evaluation.consolidate_development import (
    OUTPUT_DIR as LABEL_DIR,
)

from evaluation.evaluate_retrieval import (
    evaluate_methods,
    evaluate_candidate_recall,
    calculate_latency,
)


LEADERBOARD_VERSION = "1.0.0"

METHODS = [
    "dense",
    "sparse",
    "hybrid",
    "reranked",
]

METHOD_NAMES = {
    "dense": "Dense FAISS",
    "sparse": "Sparse BM25",
    "hybrid": "Hybrid RRF",
    "reranked": "Hybrid + Cross-Encoder",
}

K_VALUES = [1, 3, 5, 10]

PRIMARY_K = 5

OUTPUT_DIR = (
    EVALUATION_DIR
    / "reports"
    / "development_provisional"
)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def verify_artifact(path, expected_hash):

    if not path.is_file():

        raise FileNotFoundError(path)

    actual_hash = calculate_hash(path)

    if actual_hash != expected_hash:

        raise ValueError(
            f"Checksum mismatch: {path}"
        )

    return actual_hash


def get_keys(frame):

    return set(
        frame[
            ["query_id", "chunk_id"]
        ].itertuples(
            index=False,
            name=None,
        )
    )


def validate_inputs(labels, pool, rankings):

    if labels.empty or pool.empty:

        raise ValueError(
            "Empty evaluation dataset"
        )

    for name, frame in [
        ("labels", labels),
        ("pool", pool),
        ("rankings", rankings),
    ]:

        if not frame["split"].eq(
            "development"
        ).all():

            raise ValueError(
                f"Unexpected split in {name}"
            )

    for name, frame in [
        ("labels", labels),
        ("pool", pool),
    ]:

        if frame.duplicated(
            ["query_id", "chunk_id"]
        ).any():

            raise ValueError(
                f"Duplicate keys in {name}"
            )

    if get_keys(labels) != get_keys(pool):

        raise ValueError(
            "Label and candidate pool coverage mismatch"
        )

    if not pd.api.types.is_integer_dtype(
        labels["relevance"]
    ):

        raise ValueError(
            "Relevance grades must be integers"
        )

    if not labels["relevance"].isin(
        [0, 1, 2, 3]
    ).all():

        raise ValueError(
            "Invalid relevance grades"
        )

    if not labels["label_source"].eq(
        "provisional_ai"
    ).all():

        raise ValueError(
            "Unexpected label source"
        )

    if not labels["human_validated"].eq(
        False
    ).all():

        raise ValueError(
            "Unexpected human validation status"
        )

    metadata = labels.merge(
        pool[
            ["query_id", "chunk_id", "ticker"]
        ],
        on=["query_id", "chunk_id"],
        suffixes=("_label", "_pool"),
        validate="one_to_one",
    )

    if not metadata["ticker_label"].eq(
        metadata["ticker_pool"]
    ).all():

        raise ValueError(
            "Ticker mismatch"
        )

    primary_rankings = rankings[
        rankings["method"].isin(METHODS)]
    if get_keys(primary_rankings) != get_keys(labels):
        raise ValueError(
        "Primary rankings and relevance labels "
        "have inconsistent coverage"
        )

    if rankings.duplicated(
        ["query_id", "method", "chunk_id"]
    ).any():

        raise ValueError(
            "Duplicate ranked passages"
        )

    expected_methods = set(
        METHODS + ["hybrid_candidates"]
    )

    if set(rankings["method"]) != expected_methods:

        raise ValueError(
            "Unexpected retrieval methods"
        )

    for query_id in labels["query_id"].unique():

        for method in expected_methods:

            group = rankings[
                (rankings["query_id"] == query_id)
                & (rankings["method"] == method)
            ]

            expected_count = (
                20
                if method == "hybrid_candidates"
                else 10
            )

            if len(group) != expected_count:

                raise ValueError(
                    f"Incomplete ranking: "
                    f"{query_id}, {method}"
                )

            ranks = sorted(
                group["rank"].tolist()
            )

            if ranks != list(
                range(1, expected_count + 1)
            ):

                raise ValueError(
                    "Noncontiguous ranking positions"
                )

    return True


def load_inputs():

    label_manifest = read_json(
        LABEL_DIR / "manifest.json"
    )

    evaluation_manifest = read_json(
        EVALUATION_MANIFEST_PATH
    )

    label_path = (
        LABEL_DIR
        / "relevance_judgments.parquet"
    )

    label_hash = verify_artifact(
        label_path,
        label_manifest["artifacts"][
            label_path.name
        ]["sha256"],
    )

    pool_hash = verify_artifact(
        EVALUATION_POOL_PATH,
        evaluation_manifest["artifacts"][
            "pool_sha256"
        ],
    )

    ranking_hash = verify_artifact(
        EVALUATION_RANKINGS_PATH,
        evaluation_manifest["artifacts"][
            "rankings_sha256"
        ],
    )

    labels = pd.read_parquet(label_path)

    pool = pd.read_parquet(
        EVALUATION_POOL_PATH
    )

    rankings = pd.read_parquet(
        EVALUATION_RANKINGS_PATH
    )

    pool = pool[
        pool["split"] == "development"
    ].copy()

    rankings = rankings[
        rankings["split"] == "development"
    ].copy()

    validate_inputs(
        labels,
        pool,
        rankings,
    )

    if len(labels) != 604:

        raise ValueError(
            "Expected 604 development judgments"
        )

    if labels["query_id"].nunique() != 30:

        raise ValueError(
            "Expected 30 development queries"
        )

    provenance = {
        "labels_sha256": label_hash,
        "pool_sha256": pool_hash,
        "rankings_sha256": ranking_hash,
        "label_manifest_sha256": calculate_hash(
            LABEL_DIR / "manifest.json"
        ),
    }

    return labels, rankings, provenance


def build_leaderboard(summary):

    board = summary[
        summary["k"] == PRIMARY_K
    ].copy()

    if set(board["method"]) != set(METHODS):

        raise ValueError(
            "Missing leaderboard methods"
        )

    if board["method"].duplicated().any():

        raise ValueError(
            "Duplicate leaderboard methods"
        )

    board = board.sort_values(
        ["ndcg", "mrr", "precision", "method"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    board.insert(
        0,
        "leaderboard_rank",
        range(1, len(board) + 1),
    )

    board.insert(
        2,
        "method_name",
        board["method"].map(METHOD_NAMES),
    )

    return board


def run_evaluation():

    start = time.perf_counter()

    labels, rankings, provenance = (
        load_inputs()
    )

    query_ids = sorted(
        labels["query_id"].unique().tolist()
    )

    details, summary = evaluate_methods(
        labels=labels,
        rankings=rankings,
        query_ids=query_ids,
        k_values=K_VALUES,
    )

    diagnostics = evaluate_candidate_recall(
        labels,
        rankings,
        query_ids,
    )

    latency = calculate_latency(
        query_ids
    )

    details = pd.DataFrame(details)

    summary = pd.DataFrame(summary)

    diagnostics = pd.DataFrame(
        diagnostics
    )

    leaderboard = build_leaderboard(
        summary
    )

    if not summary["judgment_coverage"].eq(
        1.0
    ).all():

        raise ValueError(
            "Incomplete judgment coverage"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    details.to_parquet(
        OUTPUT_DIR / "query_metrics.parquet",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "method_comparison.csv",
        index=False,
    )

    leaderboard.to_csv(
        OUTPUT_DIR / "leaderboard_at_5.csv",
        index=False,
    )

    diagnostics.to_csv(
        OUTPUT_DIR / "candidate_diagnostics.csv",
        index=False,
    )

    if isinstance(latency, pd.DataFrame):

        latency.to_csv(
            OUTPUT_DIR / "latency.csv",
            index=False,
        )

        latency_records = json.loads(
            latency.to_json(orient="records")
        )

    else:

        latency_records = latency

    report = {
        "leaderboard_version": (
            LEADERBOARD_VERSION
        ),
        "split": "development",
        "label_source": "provisional_ai",
        "human_validated": False,
        "total_queries": len(query_ids),
        "total_judgments": len(labels),
        "total_methods": len(METHODS),
        "k_values": K_VALUES,
        "primary_metric": "ndcg@5",
        "recall_definition": (
            "Recall against known relevant "
            "pooled candidates"
        ),
        "leaderboard": json.loads(
            leaderboard.to_json(
                orient="records"
            )
        ),
        "latency": latency_records,
        "source_artifacts": provenance,
        "processing_seconds": (
            time.perf_counter() - start
        ),
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    write_json(
        OUTPUT_DIR / "evaluation_report.json",
        report,
    )

    print("=" * 70)
    print("FINRESEARCH AI — RETRIEVAL LEADERBOARD")
    print("=" * 70)

    print("Development queries:", len(query_ids))
    print("Relevance judgments:", len(labels))
    print("Primary metric: NDCG@5")

    columns = [
        "leaderboard_rank",
        "method_name",
        "precision",
        "recall",
        "mrr",
        "map",
        "ndcg",
        "hit_rate",
    ]

    print("\nLEADERBOARD AT K=5")

    print(
        leaderboard[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nALL CUTOFFS")

    print(
        summary.round(4)
        .to_string(index=False)
    )

    print("\nOutput:", OUTPUT_DIR)

    return report


if __name__ == "__main__":

    run_evaluation()
