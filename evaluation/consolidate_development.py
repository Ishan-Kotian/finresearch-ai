import json
import sqlite3
import hashlib

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

from config.settings import BASE_DIR

from evaluation.batch_judge import (
    load_candidate_pool,
    calculate_hash,
    write_json,
)

from evaluation.recover_judge_v3 import (
    validate_result,
)

from evaluation.batch_judge_v2 import (
    validate_checkpoint,
)


DATASET_VERSION = "1.0.0"

ROOT = (
    BASE_DIR
    / "data/evaluation/ai_judgments"
)

V2_DIR = ROOT / "development_v2"

V3_DIR = ROOT / "development_v3/recovery"

CALIBRATION_DIR = (
    ROOT / "cross_version_calibration"
)

OUTPUT_DIR = ROOT / "consolidated_development"


def record_key(record):

    return (
        record["query_id"],
        record["chunk_id"],
    )


def hash_text(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def read_checkpoint(path):

    if not path.exists():

        raise FileNotFoundError(path)

    connection = sqlite3.connect(
        f"{path.resolve().as_uri()}?mode=ro",
        uri=True,
    )

    try:

        rows = connection.execute(
            """
            SELECT query_id, chunk_id, payload
            FROM judgments
            ORDER BY query_id, chunk_id
            """
        ).fetchall()

    finally:

        connection.close()

    records = []

    for query_id, chunk_id, payload in rows:

        record = json.loads(payload)

        if record_key(record) != (
            query_id, chunk_id
        ):

            raise ValueError(
                "Checkpoint key mismatch"
            )

        records.append(record)

    return records


def validate_calibration(report):

    if (
        report["total_sample"] != 50
        or report["completed"] != 50
        or report["remaining"] != 0
    ):

        raise ValueError(
            "Calibration is incomplete"
        )

    metrics = report["metrics"]

    agreement = metrics["agreement_metrics"]

    checks = {
        "exact_agreement": (
            metrics["exact_agreement"] >= 0.80
        ),
        "within_one_grade": (
            metrics["within_one_grade"] >= 0.95
        ),
        "binary_agreement": (
            metrics["binary_agreement"] >= 0.90
        ),
        "cohen_kappa": (
            agreement["cohen_kappa"] >= 0.60
        ),
        "weighted_kappa": (
            agreement["quadratic_weighted_kappa"]
            >= 0.75
        ),
        "mean_absolute_difference": (
            metrics["mean_absolute_difference"]
            <= 0.30
        ),
        "severe_disagreements": (
            metrics["severe_disagreements"]
            / report["completed"] <= 0.05
        ),
    }

    if not all(checks.values()):

        raise ValueError(
            f"Calibration criteria failed: {checks}"
        )

    return checks


def validate_coverage(
    pool_records,
    v2_records,
    v3_records,
):

    pool_keys = [
        record_key(row)
        for row in pool_records
    ]

    v2_keys = [
        record_key(row)
        for row in v2_records
    ]

    v3_keys = [
        record_key(row)
        for row in v3_records
    ]

    for name, keys in [
        ("pool", pool_keys),
        ("V2", v2_keys),
        ("V3", v3_keys),
    ]:

        if len(keys) != len(set(keys)):

            raise ValueError(
                f"Duplicate keys in {name}"
            )

    if set(v2_keys) & set(v3_keys):

        raise ValueError(
            "Overlapping V2 and V3 judgments"
        )

    combined = set(v2_keys) | set(v3_keys)

    expected = set(pool_keys)

    if combined != expected:

        raise ValueError(
            "Coverage mismatch: "
            f"missing={len(expected - combined)}, "
            f"unexpected={len(combined - expected)}"
        )

    return True


def normalize_judgment(
    judgment,
    source,
    version,
):

    if record_key(judgment) != record_key(source):

        raise ValueError(
            "Judgment key mismatch"
        )

    if (
        source["split"] != "development"
        or judgment["split"] != "development"
    ):

        raise ValueError(
            "Non-development record detected"
        )

    if judgment["ticker"] != source["ticker"]:

        raise ValueError(
            "Ticker mismatch"
        )

    if judgment["source_url"] != source["source_url"]:

        raise ValueError(
            "Source URL mismatch"
        )

    grade = judgment["relevance"]

    if type(grade) is not int or grade not in range(4):

        raise ValueError(
            "Invalid relevance grade"
        )

    passage = source["text"]

    if judgment["passage_sha256"] != hash_text(passage):

        raise ValueError(
            "Passage checksum mismatch"
        )

    evidence = []

    if version == "2.0.0":

        quote = judgment["evidence_quote"]

        if quote:

            start = judgment["source_start_offset"]

            end = judgment["source_end_offset"]

            evidence.append({
                "span_id": None,
                "start_offset": start,
                "end_offset": end,
                "text": quote,
            })

    elif version == "3.0.0":

        evidence = judgment["evidence"]

    else:

        raise ValueError(
            f"Unsupported judge version: {version}"
        )

    for span in evidence:

        start = span["start_offset"]

        end = span["end_offset"]

        if not (
            0 <= start < end <= len(passage)
        ):

            raise ValueError(
                "Invalid evidence offsets"
            )

        if passage[start:end] != span["text"]:

            raise ValueError(
                "Evidence source mismatch"
            )

    if grade >= 2 and not evidence:

        raise ValueError(
            "Relevant judgment lacks evidence"
        )

    if grade == 0 and evidence:

        raise ValueError(
            "Irrelevant judgment contains evidence"
        )

    return {
        "query_id": source["query_id"],
        "chunk_id": source["chunk_id"],
        "ticker": source["ticker"],
        "split": "development",
        "query": source["query"],
        "category": source["category"],
        "difficulty": source["difficulty"],
        "document_id": source["document_id"],
        "form": source["form"],
        "filing_date": str(source["filing_date"]),
        "section_name": source["section_name"],
        "source_url": source["source_url"],
        "text": passage,
        "relevance": grade,
        "is_relevant": grade >= 2,
        "explanation": judgment["explanation"],
        "judge_version": version,
        "model": judgment["model"],
        "model_digest": judgment["model_digest"],
        "prompt_version": judgment["prompt_version"],
        "prompt_sha256": judgment["prompt_sha256"],
        "input_sha256": judgment["input_sha256"],
        "passage_sha256": judgment["passage_sha256"],
        "evidence_count": len(evidence),
        "evidence_json": json.dumps(
            evidence,
            ensure_ascii=False,
        ),
        "latency_ms": judgment["latency_ms"],
        "judged_at": judgment["judged_at"],
        "label_source": "provisional_ai",
        "human_validated": False,
        "dataset_version": DATASET_VERSION,
    }


def build_dataset():

    calibration = load_json(
        CALIBRATION_DIR / "calibration_report.json"
    )

    calibration_checks = validate_calibration(
        calibration
    )

    pool = load_candidate_pool()

    development = pool[
        pool["split"] == "development"
    ]

    pool_records = development.to_dict(
        orient="records"
    )

    lookup = {
        record_key(row): row
        for row in pool_records
    }

    v2_records = read_checkpoint(
        V2_DIR / "checkpoint.sqlite3"
    )

    v3_records = read_checkpoint(
        V3_DIR / "checkpoint.sqlite3"
    )

    v2_identity = load_json(
        V2_DIR / "manifest.json"
    )

    v3_identity = load_json(
        V3_DIR / "manifest.json"
    )

    calibration_identity = load_json(
        CALIBRATION_DIR / "manifest.json"
    )

    baseline_hash = calculate_hash(
        V2_DIR / "judgments.parquet"
    )

    if (
        v3_identity["v2_judgments_sha256"]
        != baseline_hash
        or calibration_identity["v2_judgments_sha256"]
        != baseline_hash
    ):

        raise ValueError(
            "V2 baseline changed after calibration"
        )

    if (
        calibration_identity["model_digest"]
        != v3_identity["model_digest"]
    ):

        raise ValueError(
            "Calibration model digest mismatch"
        )

    validate_coverage(
        pool_records,
        v2_records,
        v3_records,
    )

    normalized = []

    for version, judgments in [
        ("2.0.0", v2_records),
        ("3.0.0", v3_records),
    ]:

        for judgment in judgments:

            source = lookup[
                record_key(judgment)
            ]

            if version == "2.0.0":

                validate_checkpoint(
                    judgment,
                    source,
                    v2_identity,
                )

            else:

                validate_result(
                    judgment,
                    source,
                    v3_identity,
                )

            normalized.append(
                normalize_judgment(
                    judgment,
                    source,
                    version,
                )
            )

    frame = pd.DataFrame(normalized)

    frame = frame.sort_values(
        ["query_id", "chunk_id"]
    ).reset_index(drop=True)

    if frame["model_digest"].nunique() != 1:

        raise ValueError(
            "Multiple model digests detected"
        )

    query_summary = (
        frame.groupby(
            ["query_id", "ticker"],
            as_index=False,
        )
        .agg(
            total_passages=("chunk_id", "size"),
            relevant_passages=("is_relevant", "sum"),
            mean_relevance=("relevance", "mean"),
        )
    )

    query_summary["relevance_rate"] = (
        query_summary["relevant_passages"]
        / query_summary["total_passages"]
    )

    summary = {
        "dataset_version": DATASET_VERSION,
        "split": "development",
        "label_source": "provisional_ai",
        "human_validated": False,
        "total_judgments": len(frame),
        "expected_judgments": len(pool_records),
        "coverage_percentage": (
            len(frame) / len(pool_records) * 100
        ),
        "total_queries": int(
            frame["query_id"].nunique()
        ),
        "total_companies": int(
            frame["ticker"].nunique()
        ),
        "judge_distribution": dict(
            Counter(frame["judge_version"])
        ),
        "relevance_distribution": {
            str(grade): int(count)
            for grade, count in
            frame["relevance"].value_counts().items()
        },
        "company_distribution": dict(
            Counter(frame["ticker"])
        ),
        "relevant_passages": int(
            frame["is_relevant"].sum()
        ),
        "irrelevant_or_marginal_passages": int(
            (~frame["is_relevant"]).sum()
        ),
        "queries_without_relevant_evidence": int(
            (
                query_summary["relevant_passages"] == 0
            ).sum()
        ),
        "total_evidence_spans": int(
            frame["evidence_count"].sum()
        ),
        "duplicate_keys": int(
            frame.duplicated(
                ["query_id", "chunk_id"]
            ).sum()
        ),
        "calibration_checks": calibration_checks,
        "calibration_exact_agreement": (
            calibration["metrics"]["exact_agreement"]
        ),
        "calibration_binary_agreement": (
            calibration["metrics"]["binary_agreement"]
        ),
        "model_digest": frame["model_digest"].iloc[0],
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    return frame, query_summary, summary


def save_dataset(
    frame,
    query_summary,
    summary,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    parquet_path = (
        OUTPUT_DIR / "relevance_judgments.parquet"
    )

    csv_path = (
        OUTPUT_DIR / "relevance_labels.csv"
    )

    query_path = (
        OUTPUT_DIR / "query_summary.csv"
    )

    manifest_path = (
        OUTPUT_DIR / "manifest.json"
    )

    if manifest_path.exists():

        raise FileExistsError(
            "Consolidated dataset already exists. "
            "Archive it before rebuilding."
        )

    frame.to_parquet(
        parquet_path,
        index=False,
    )

    frame[
        [
            "query_id",
            "chunk_id",
            "ticker",
            "split",
            "relevance",
            "judge_version",
            "label_source",
            "human_validated",
        ]
    ].to_csv(
        csv_path,
        index=False,
    )

    query_summary.to_csv(
        query_path,
        index=False,
    )

    summary["artifacts"] = {
        path.name: {
            "sha256": calculate_hash(path),
            "size_bytes": path.stat().st_size,
        }
        for path in [
            parquet_path,
            csv_path,
            query_path,
        ]
    }

    summary["source_artifacts"] = {
        "v2_manifest_sha256": calculate_hash(
            V2_DIR / "manifest.json"
        ),
        "v3_manifest_sha256": calculate_hash(
            V3_DIR / "manifest.json"
        ),
        "calibration_report_sha256": calculate_hash(
            CALIBRATION_DIR / "calibration_report.json"
        ),
        "consolidation_code_sha256": calculate_hash(
            Path(__file__)
        ),
    }

    write_json(
        OUTPUT_DIR / "summary.json",
        summary,
    )

    write_json(
        manifest_path,
        summary,
    )

    return summary


def main():

    print("=" * 60)
    print("FINRESEARCH AI — DATASET CONSOLIDATION")
    print("=" * 60)

    frame, query_summary, summary = build_dataset()

    report = save_dataset(
        frame,
        query_summary,
        summary,
    )

    print(json.dumps(report, indent=2))

    print("\nOutput directory:", OUTPUT_DIR)


if __name__ == "__main__":

    main()
