
import argparse
import hashlib
import json

from datetime import datetime, timezone

import pandas as pd

from config.settings import (
    EVALUATION_DIR,
    EVALUATION_LABELS_PATH,
    EVALUATION_POOL_PATH,
    EVALUATION_RANKINGS_PATH,
    EVALUATION_MANIFEST_PATH,
    EVALUATION_K_VALUES,
    EVALUATION_RELEVANCE_THRESHOLD,
)

from evaluation.metrics import (
    evaluate_query,
    aggregate_metrics,
)


# ==========================================
# CONFIGURATION
# ==========================================

METHODS = [
    "dense",
    "sparse",
    "hybrid",
    "reranked",
]

METRIC_COLUMNS = [
    "precision",
    "recall",
    "hit_rate",
    "mrr",
    "map",
    "ndcg",
    "judgment_coverage",
]


# ==========================================
# ARTIFACT INTEGRITY
# ==========================================

def calculate_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def verify_artifacts():

    manifest = json.loads(
        EVALUATION_MANIFEST_PATH.read_text(
            encoding="utf-8"
        )
    )

    artifacts = manifest["artifacts"]

    checks = [
        (
            EVALUATION_POOL_PATH,
            artifacts["pool_sha256"],
        ),
        (
            EVALUATION_RANKINGS_PATH,
            artifacts["rankings_sha256"],
        ),
    ]

    for path, expected_hash in checks:

        if calculate_hash(path) != expected_hash:

            raise ValueError(
                f"Artifact checksum mismatch: {path}"
            )

    return manifest


# ==========================================
# LOAD EVALUATION DATA
# ==========================================

def load_data():

    manifest = verify_artifacts()

    pool = pd.read_parquet(
        EVALUATION_POOL_PATH
    )

    labels = pd.read_csv(
        EVALUATION_LABELS_PATH,
        keep_default_na=False,
    )

    rankings = pd.read_parquet(
        EVALUATION_RANKINGS_PATH
    )

    labels = validate_data(
        pool,
        labels,
        rankings,
    )

    return labels, rankings, manifest


# ==========================================
# VALIDATE LABELS AND RANKINGS
# ==========================================

def validate_data(pool, labels, rankings):

    labels = labels.copy()

    keys = ["query_id", "chunk_id"]

    if labels.duplicated(keys).any():
        raise ValueError(
            "Duplicate relevance judgments"
        )

    if pool.duplicated(keys).any():
        raise ValueError(
            "Duplicate pooled candidates"
        )

    pool_keys = set(
        zip(pool["query_id"], pool["chunk_id"])
    )

    label_keys = set(
        zip(labels["query_id"], labels["chunk_id"])
    )

    if pool_keys != label_keys:

        raise ValueError(
            "Labels do not match the candidate pool"
        )

    metadata = pool[
        keys + ["ticker", "split"]
    ].merge(
        labels[keys + ["ticker", "split"]],
        on=keys,
        suffixes=("_pool", "_label"),
        validate="one_to_one",
    )

    for column in ["ticker", "split"]:

        if not metadata[
            f"{column}_pool"
        ].eq(
            metadata[f"{column}_label"]
        ).all():

            raise ValueError(
                f"Label metadata mismatch: {column}"
            )

    raw = (
        labels["relevance"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    numeric = pd.to_numeric(
        raw.replace("", pd.NA),
        errors="coerce",
    )

    invalid = (
        raw.ne("")
        & ~numeric.isin([0, 1, 2, 3])
    )

    if invalid.any():

        raise ValueError(
            "Invalid relevance grades"
        )

    labels["relevance"] = (
        numeric.astype("Int64")
    )

    if rankings.duplicated(
        ["query_id", "method", "chunk_id"]
    ).any():

        raise ValueError(
            "Duplicate ranked chunks"
        )

    if rankings.duplicated(
        ["query_id", "method", "rank"]
    ).any():

        raise ValueError(
            "Duplicate ranking positions"
        )

    main = rankings[
        rankings["method"].isin(METHODS)
    ]

    ranking_keys = set(
        zip(main["query_id"], main["chunk_id"])
    )

    if ranking_keys != pool_keys:

        raise ValueError(
            "Primary rankings do not match the pool"
        )

    for _, group in rankings.groupby(
        ["query_id", "method"]
    ):

        ranks = sorted(group["rank"].tolist())

        if ranks != list(
            range(1, len(ranks) + 1)
        ):

            raise ValueError(
                "Non-contiguous ranking positions"
            )

    return labels


# ==========================================
# SELECT COMPLETED QUESTIONS
# ==========================================

def select_completed_queries(
    labels,
    split="development",
):

    selected = labels[
        labels["split"] == split
    ]

    progress = (
        selected.groupby("query_id")
        .agg(
            total=("chunk_id", "size"),
            labeled=("relevance", "count"),
        )
    )

    completed = progress[
        progress["total"]
        == progress["labeled"]
    ]

    return completed.index.tolist()


# ==========================================
# BUILD QUERY RELEVANCE JUDGMENTS
# ==========================================

def build_qrels(labels, query_id):

    selected = labels[
        labels["query_id"] == query_id
    ]

    if selected.empty:

        raise ValueError(
            f"Unknown query: {query_id}"
        )

    if selected["relevance"].isna().any():

        raise ValueError(
            f"Incomplete judgments: {query_id}"
        )

    return {
        row.chunk_id: int(row.relevance)
        for row in selected.itertuples()
    }


# ==========================================
# GET METHOD RANKINGS
# ==========================================

def get_ranked_ids(
    rankings,
    query_id,
    method,
):

    selected = rankings[
        (rankings["query_id"] == query_id)
        & (rankings["method"] == method)
    ].sort_values("rank")

    return selected["chunk_id"].tolist()


# ==========================================
# EVALUATE ALL RETRIEVAL METHODS
# ==========================================

def evaluate_methods(
    labels,
    rankings,
    query_ids,
    k_values=None,
):

    if k_values is None:
        k_values = EVALUATION_K_VALUES

    records = []
    summary = []

    for method in METHODS:

        for k in k_values:

            query_results = []

            for query_id in query_ids:

                qrels = build_qrels(
                    labels,
                    query_id,
                )

                ranked_ids = get_ranked_ids(
                    rankings,
                    query_id,
                    method,
                )

                result = evaluate_query(
                    ranked_ids=ranked_ids,
                    relevance=qrels,
                    k=k,
                    threshold=(
                        EVALUATION_RELEVANCE_THRESHOLD
                    ),
                    require_complete_judgments=True,
                )

                metadata = labels[
                    labels["query_id"] == query_id
                ].iloc[0]

                records.append({

                    "query_id": query_id,

                    "ticker": metadata["ticker"],

                    "split": metadata["split"],

                    "method": method,

                    **result.model_dump(),
                })

                query_results.append(result)

            if query_results:

                aggregated = aggregate_metrics(
                    query_results
                )

                summary.append({

                    "method": method,

                    **aggregated,
                })

    return (
        pd.DataFrame(records),
        pd.DataFrame(summary),
    )


# ==========================================
# HYBRID CANDIDATE DIAGNOSTICS
# ==========================================

def evaluate_candidate_recall(
    labels,
    rankings,
    query_ids,
):

    records = []

    for query_id in query_ids:

        qrels = build_qrels(
            labels,
            query_id,
        )

        candidates = get_ranked_ids(
            rankings,
            query_id,
            "hybrid_candidates",
        )

        relevant = {
            chunk_id
            for chunk_id, grade in qrels.items()
            if grade >= EVALUATION_RELEVANCE_THRESHOLD
        }

        candidate_set = set(candidates)

        known_hits = len(
            candidate_set & relevant
        )

        judged = len(
            candidate_set & set(qrels)
        )

        records.append({

            "query_id": query_id,

            "candidate_count": len(candidates),

            "known_relevant": len(relevant),

            "known_relevant_candidates": known_hits,

            "pooled_candidate_recall": (
                known_hits / len(relevant)
                if relevant else 0.0
            ),

            "judgment_coverage": (
                judged / len(candidates)
                if candidates else 0.0
            ),
        })

    return pd.DataFrame(records)


# ==========================================
# LATENCY STATISTICS
# ==========================================

def calculate_latency(query_ids):

    path = (
        EVALUATION_DIR
        / "retrieval_latencies.parquet"
    )

    latency = pd.read_parquet(path)

    latency = latency[
        latency["query_id"].isin(query_ids)
        & latency["method"].isin(METHODS)
    ]

    records = []

    for method, group in latency.groupby(
        "method"
    ):

        records.append({

            "method": method,

            "mean_latency_ms": float(
                group["latency_ms"].mean()
            ),

            "p50_latency_ms": float(
                group["latency_ms"].quantile(0.50)
            ),

            "p95_latency_ms": float(
                group["latency_ms"].quantile(0.95)
            ),

            "requests": len(group),
        })

    return pd.DataFrame(records)


# ==========================================
# SAVE EVALUATION REPORT
# ==========================================

def save_report(
    details,
    summary,
    diagnostics,
    latency,
    labels,
    query_ids,
    split,
    manifest,
):

    output_dir = (
        EVALUATION_DIR / "reports" / split
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = summary.merge(
        latency,
        on="method",
        how="left",
    )

    details.to_parquet(
        output_dir / "query_metrics.parquet",
        index=False,
    )

    summary.to_csv(
        output_dir / "method_comparison.csv",
        index=False,
    )

    diagnostics.to_csv(
        output_dir / "candidate_diagnostics.csv",
        index=False,
    )

    total_questions = int(
        labels.loc[
            labels["split"] == split,
            "query_id",
        ].nunique()
    )

    report = {

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset_version": manifest[
            "dataset_version"
        ],

        "split": split,

        "total_questions": total_questions,

        "evaluated_questions": len(query_ids),

        "question_coverage": (
            len(query_ids) / total_questions
            if total_questions else 0.0
        ),

        "evaluation_status": (
            "complete_split"
            if len(query_ids) == total_questions
            else "partial_pilot"
        ),

        "query_ids": query_ids,

        "relevance_threshold": (
            EVALUATION_RELEVANCE_THRESHOLD
        ),

        "k_values": EVALUATION_K_VALUES,

        "labels_sha256": calculate_hash(
            EVALUATION_LABELS_PATH
        ),

        "rankings_sha256": calculate_hash(
            EVALUATION_RANKINGS_PATH
        ),

        "source_index_sha256": manifest[
            "source_index_sha256"
        ],

        "method_comparison": json.loads(
            summary.to_json(orient="records")
        ),

        "candidate_diagnostics": {

            "mean_pooled_candidate_recall": float(
                diagnostics[
                    "pooled_candidate_recall"
                ].mean()
            ),

            "mean_judgment_coverage": float(
                diagnostics[
                    "judgment_coverage"
                ].mean()
            ),
        },

        "limitations": [
            "Recall is relative to pooled judgments.",
            "Partial evaluations may have selection bias.",
            "Latency uses saved candidate-pooling timings.",
            "Candidate diagnostics may include unjudged passages.",
        ],
    }

    report_path = (
        output_dir / "evaluation_report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nRETRIEVAL EVALUATION")
    print("=" * 75)

    print("Dataset split:", split)
    print("Evaluation status:", report["evaluation_status"])
    print("Questions evaluated:", len(query_ids))
    print("Total questions:", total_questions)

    for k in EVALUATION_K_VALUES:

        comparison = summary[
            summary["k"] == k
        ]

        columns = [
            "method",
            "precision",
            "recall",
            "mrr",
            "map",
            "ndcg",
            "hit_rate",
            "mean_latency_ms",
        ]

        print(f"\nMETRICS AT K = {k}")

        print(
            comparison[columns]
            .round(4)
            .to_string(index=False)
        )

    print("\nCandidate diagnostics:")

    print(
        json.dumps(
            report["candidate_diagnostics"],
            indent=2,
        )
    )

    print("\nReport saved:", report_path)


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["development", "test"],
        default="development",
    )

    parser.add_argument(
        "--require-full",
        action="store_true",
    )

    args = parser.parse_args()

    labels, rankings, manifest = load_data()

    query_ids = select_completed_queries(
        labels,
        split=args.split,
    )

    total_questions = labels.loc[
        labels["split"] == args.split,
        "query_id",
    ].nunique()

    print("\nEVALUATION READINESS")
    print("=" * 60)

    print("Split:", args.split)

    print(
        "Completed questions:",
        f"{len(query_ids)}/{total_questions}",
    )

    if not query_ids:

        print(
            "\nNo fully annotated questions."
            "\nComplete at least one question "
            "in the annotation studio."
            "\nNo accuracy report generated."
        )

        return

    if (
        args.require_full
        or args.split == "test"
    ) and len(query_ids) != total_questions:

        raise SystemExit(
            "Full split annotation is required."
        )

    details, summary = evaluate_methods(
        labels,
        rankings,
        query_ids,
    )

    diagnostics = evaluate_candidate_recall(
        labels,
        rankings,
        query_ids,
    )

    latency = calculate_latency(
        query_ids
    )

    save_report(
        details,
        summary,
        diagnostics,
        latency,
        labels,
        query_ids,
        args.split,
        manifest,
    )


if __name__ == "__main__":
    main()
