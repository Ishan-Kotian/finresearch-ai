import argparse
import json
import time
import sqlite3

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from evaluation.batch_judge import (
    load_candidate_pool,
    calculate_hash,
    write_json,
)

from evaluation.llm_judge_v3 import (
    FinancialLLMJudgeV3,
)

from evaluation.recover_judge_v3 import (
    validate_result,
)

from evaluation.checkpoint_store import (
    JudgmentCheckpointStore,
)

from evaluation.judge_agreement import (
    calculate_agreement,
)

from evaluation.llm_judge_v3 import (
    JUDGE_VERSION,
)

from config.settings import BASE_DIR


CALIBRATION_VERSION = "1.0.0"

RANDOM_SEED = 42

COMPANIES = [
    "AAPL",
    "AMD",
    "GOOGL",
    "MSFT",
    "NVDA",
]

SAMPLES_PER_COMPANY = 10

ROOT = (
    BASE_DIR
    / "data/evaluation/ai_judgments"
)

V2_DATABASE = (
    ROOT
    / "development_v2/checkpoint.sqlite3"
)

OUTPUT_DIR = (
    ROOT
    / "cross_version_calibration"
)


def record_key(record):

    return (
        record["query_id"],
        record["chunk_id"],
    )


def load_v2_judgments():

    if not V2_DATABASE.exists():

        raise FileNotFoundError(
            V2_DATABASE
        )

    with sqlite3.connect(
        f"{V2_DATABASE.resolve().as_uri()}?mode=ro",
        uri=True,
    ) as connection:

        rows = connection.execute(
            """
            SELECT payload
            FROM judgments
            ORDER BY query_id, chunk_id
            """
        ).fetchall()

    records = [
        json.loads(row[0])
        for row in rows
    ]

    if len(records) != len({
        record_key(row)
        for row in records
    }):

        raise ValueError(
            "Duplicate V2 judgments"
        )

    return records


def select_calibration_sample(
    judgments,
    samples_per_company=SAMPLES_PER_COMPANY,
    seed=RANDOM_SEED,
):

    if samples_per_company < 1:

        raise ValueError(
            "Sample size must be positive"
        )

    frame = pd.DataFrame(judgments)

    if frame.empty:

        raise ValueError(
            "No V2 judgments available"
        )

    if frame.duplicated(
        ["query_id", "chunk_id"]
    ).any():

        raise ValueError(
            "Duplicate calibration candidates"
        )

    if not frame["split"].eq(
        "development"
    ).all():

        raise ValueError(
            "Non-development labels detected"
        )

    selected = []

    for ticker in COMPANIES:

        company = frame[
            frame["ticker"] == ticker
        ].sort_values(
            ["query_id", "chunk_id"]
        )

        if len(company) < samples_per_company:

            raise ValueError(
                f"Insufficient samples: {ticker}"
            )

        sample = company.sample(
            n=samples_per_company,
            random_state=seed,
        )

        selected.append(sample)

    combined = pd.concat(
        selected,
        ignore_index=True,
    ).sort_values(
        ["ticker", "query_id", "chunk_id"]
    )

    return combined.to_dict(
        orient="records"
    )


def build_calibration_records():

    v2_judgments = load_v2_judgments()

    selected = select_calibration_sample(
        v2_judgments
    )

    pool = load_candidate_pool()

    development = pool[
        pool["split"] == "development"
    ]

    lookup = {
        record_key(row): row

        for row in development.to_dict(
            orient="records"
        )
    }

    records = []

    for judgment in selected:

        key = record_key(judgment)

        if key not in lookup:

            raise ValueError(
                f"Unknown V2 record: {key}"
            )

        source = lookup[key]

        if judgment["ticker"] != source["ticker"]:

            raise ValueError(
                "Ticker mismatch"
            )

        records.append({
            "record": source,
            "v2_judgment": judgment,
        })

    return records


def build_comparison(
    v2_judgment,
    v3_judgment,
):

    if record_key(v2_judgment) != record_key(
        v3_judgment
    ):

        raise ValueError(
            "Judgment key mismatch"
        )

    if v2_judgment["ticker"] != v3_judgment["ticker"]:

        raise ValueError(
            "Judgment ticker mismatch"
        )

    v2_grade = v2_judgment["relevance"]

    v3_grade = v3_judgment["relevance"]

    if (
        type(v2_grade) is not int
        or type(v3_grade) is not int
        or v2_grade not in range(4)
        or v3_grade not in range(4)
    ):

        raise ValueError(
            "Invalid relevance grade"
        )

    difference = v3_grade - v2_grade

    return {
        "query_id": v2_judgment["query_id"],
        "chunk_id": v2_judgment["chunk_id"],
        "ticker": v2_judgment["ticker"],
        "v2_relevance": v2_grade,
        "v3_relevance": v3_grade,
        "grade_difference": difference,
        "absolute_difference": abs(difference),
        "exact_agreement": difference == 0,
        "within_one_grade": abs(difference) <= 1,
        "binary_agreement": (
            (v2_grade >= 2) == (v3_grade >= 2)
        ),
        "v2_explanation": (
            v2_judgment["explanation"]
        ),
        "v3_explanation": (
            v3_judgment["explanation"]
        ),
        "v3_evidence_ids": (
            v3_judgment["evidence_ids"]
        ),
        "source_url": (
            v3_judgment["source_url"]
        ),
    }


def summarize_comparisons(comparisons):

    if not comparisons:

        raise ValueError(
            "No comparisons available"
        )

    frame = pd.DataFrame(comparisons)

    v2 = frame["v2_relevance"].tolist()

    v3 = frame["v3_relevance"].tolist()

    agreement = calculate_agreement(
        v2,
        v3,
    )

    matrix = [
        [
            int(
                (
                    (frame["v2_relevance"] == a)
                    & (frame["v3_relevance"] == b)
                ).sum()
            )
            for b in range(4)
        ]
        for a in range(4)
    ]

    return {
        "total_comparisons": len(frame),
        "exact_agreement": float(
            frame["exact_agreement"].mean()
        ),
        "within_one_grade": float(
            frame["within_one_grade"].mean()
        ),
        "binary_agreement": float(
            frame["binary_agreement"].mean()
        ),
        "mean_absolute_difference": float(
            frame["absolute_difference"].mean()
        ),
        "mean_signed_difference": float(
            frame["grade_difference"].mean()
        ),
        "v3_higher_grade_count": int(
            (frame["grade_difference"] > 0).sum()
        ),
        "v3_lower_grade_count": int(
            (frame["grade_difference"] < 0).sum()
        ),
        "severe_disagreements": int(
            (
                frame["absolute_difference"] >= 2
            ).sum()
        ),
        "v2_distribution": dict(
            Counter(map(str, v2))
        ),
        "v3_distribution": dict(
            Counter(map(str, v3))
        ),
        "confusion_matrix": matrix,
        "confusion_matrix_rows": "V2",
        "confusion_matrix_columns": "V3",
        "agreement_metrics": agreement,
    }


def run_calibration(limit=None):

    items = build_calibration_records()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected_keys = [
        {
            "query_id": item["record"]["query_id"],
            "chunk_id": item["record"]["chunk_id"],
            "ticker": item["record"]["ticker"],
        }
        for item in items
    ]

    lookup = {
        record_key(item["record"]): item
        for item in items
    }

    start = time.perf_counter()

    with FinancialLLMJudgeV3() as judge:

        identity = {
            "scope": "cross_version_calibration",
            "calibration_version": CALIBRATION_VERSION,
            "judge_version": JUDGE_VERSION,
            "model_digest": judge.model_digest,
            "ollama_version": (
                judge.client.health_check()
            ),
            "random_seed": RANDOM_SEED,
            "samples_per_company": (
                SAMPLES_PER_COMPANY
            ),
            "selected_records": selected_keys,
            "v2_judgments_sha256": calculate_hash(
                ROOT
                / "development_v2/judgments.parquet"
            ),
            "code_hashes": {
                name: calculate_hash(
                    BASE_DIR / name
                )
                for name in [
                    "evaluation/cross_version_calibration.py",
                    "evaluation/llm_judge_v3.py",
                    "evaluation/evidence_spans.py",
                    "evaluation/recover_judge_v3.py",
                    "evaluation/checkpoint_store.py",
                    "evaluation/judge_agreement.py",
                    "llm/judge_v3_schemas.py",
                    "llm/ollama_client.py",
                    "llm/schemas.py",
                    "prompts/relevance_judge_v3.py",
                    "config/settings.py",
                ]
            },
        }

        with JudgmentCheckpointStore(
            OUTPUT_DIR / "checkpoint.sqlite3"
        ) as store:

            store.validate_run_identity(
                identity
            )

            completed = store.completed_keys()

            if not completed.issubset(
                lookup.keys()
            ):

                raise ValueError(
                    "Unexpected calibration keys"
                )

            for payload in store.load_judgments():

                validate_result(
                    payload,
                    lookup[record_key(payload)]["record"],
                    identity,
                )

            pending = [
                item for item in items
                if record_key(item["record"])
                not in completed
            ]

            if limit is not None:

                pending = pending[:limit]

            print("=" * 60)
            print("FINRESEARCH AI — V2/V3 CALIBRATION")
            print("=" * 60)

            print("Total sample:", len(items))
            print("Already completed:", len(completed))
            print("Scheduled:", len(pending))

            for item in pending:

                record = item["record"]

                key = record_key(record)

                try:

                    result = judge.judge(record)

                    payload = result.model_dump()

                    validate_result(
                        payload,
                        record,
                        identity,
                    )

                except RuntimeError:

                    raise

                except Exception as error:

                    store.save_failure(
                        key[0],
                        key[1],
                        error,
                    )

                    print(
                        "FAILED:",
                        key[0],
                        str(error),
                        flush=True,
                    )

                    continue

                store.save_judgment(payload)

                completed.add(key)

                print(
                    f"[{len(completed)}/{len(items)}]",
                    result.query_id,
                    "| V2:", item["v2_judgment"]["relevance"],
                    "| V3:", result.relevance,
                    "|",
                    round(result.latency_ms / 1000, 3),
                    "s",
                    flush=True,
                )

            judgments = store.load_judgments()

            comparisons = [
                build_comparison(
                    lookup[record_key(row)]["v2_judgment"],
                    row,
                )
                for row in judgments
            ]

            report = {
                "calibration_version": (
                    CALIBRATION_VERSION
                ),
                "total_sample": len(items),
                "completed": len(comparisons),
                "remaining": (
                    len(items) - len(comparisons)
                ),
                "historical_failure_events": (
                    store.count_failures()
                ),
                "human_validated": False,
                "reference_labels": "provisional_v2",
                "session_seconds": (
                    time.perf_counter() - start
                ),
                "created_at": datetime.now(
                    timezone.utc
                ).isoformat(),
            }

            if comparisons:

                report["metrics"] = (
                    summarize_comparisons(
                        comparisons
                    )
                )

                frame = pd.DataFrame(
                    comparisons
                )

                frame.to_csv(
                    OUTPUT_DIR / "comparisons.csv",
                    index=False,
                )

                frame[
                    ~frame["exact_agreement"]
                ].to_csv(
                    OUTPUT_DIR / "disagreements.csv",
                    index=False,
                )

            write_json(
                OUTPUT_DIR / "manifest.json",
                identity,
            )

            write_json(
                OUTPUT_DIR / "calibration_report.json",
                report,
            )

            print("\nCALIBRATION REPORT")

            print(
                json.dumps(
                    report,
                    indent=2,
                )
            )

            return report


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:

        parser.error(
            "--limit must be positive"
        )

    report = run_calibration(
        limit=args.limit
    )

    if (
        args.limit is None
        and report["remaining"] > 0
    ):

        raise SystemExit(2)


if __name__ == "__main__":

    main()
