import argparse
import json
import time

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from evaluation.batch_judge import (
    load_candidate_pool,
    calculate_hash,
    write_json,
)

from evaluation.llm_judge_v3 import (
    FinancialLLMJudgeV3,
    JUDGE_VERSION,
)


BASE_DIR = Path(
    "data/evaluation/ai_judgments"
)

QUEUE_PATH = (
    BASE_DIR
    / "development_v2"
    / "review_queue.json"
)

OUTPUT_DIR = (
    BASE_DIR
    / "development_v3"
    / "benchmarks"
)


def load_recovery_records():

    queue = json.loads(
        QUEUE_PATH.read_text()
    )

    pool = load_candidate_pool()

    development = pool[
        pool["split"] == "development"
    ]

    lookup = {
        (
            record["query_id"],
            record["chunk_id"],
        ): record

        for record in development.to_dict(
            orient="records"
        )
    }

    records = []

    seen = set()

    for item in queue:

        key = (
            item["query_id"],
            item["chunk_id"],
        )

        if key in seen:

            raise ValueError(
                f"Duplicate recovery record: {key}"
            )

        if key not in lookup:

            raise ValueError(
                f"Unknown development record: {key}"
            )

        record = lookup[key]

        if record["text"] != item["text"]:

            raise ValueError(
                f"Recovery passage mismatch: {key}"
            )

        if record["source_url"] != item["source_url"]:

            raise ValueError(
                f"Recovery source mismatch: {key}"
            )

        records.append(record)

        seen.add(key)

    return records


def summarize_latency(values):

    if not values:

        return None

    return {
        "mean_ms": float(np.mean(values)),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "max_ms": float(np.max(values)),
    }


def run_benchmark(limit=5):

    records = load_recovery_records()

    total_queue_records = len(records)

    records = records[:limit]

    if not records:

        raise ValueError(
            "Recovery queue is empty"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    output = (
        OUTPUT_DIR
        / f"benchmark_{timestamp}.json"
    )

    results = []

    failures = []

    start = time.perf_counter()

    queue_hash = calculate_hash(
        QUEUE_PATH
    )

    print("=" * 60)
    print("FINRESEARCH AI — JUDGE V3 BENCHMARK")
    print("=" * 60)

    print("Recovery queue:", total_queue_records)
    print("Selected passages:", len(records))
    print("Judge version:", JUDGE_VERSION)

    with FinancialLLMJudgeV3() as judge:

        model_digest = judge.model_digest

        for index, record in enumerate(
            records,
            start=1,
        ):

            try:

                result = judge.judge(record)

                results.append(
                    result.model_dump()
                )

                print(
                    f"[{index}/{len(records)}]",
                    result.query_id,
                    "| Grade:", result.relevance,
                    "| Evidence:", result.evidence_ids,
                    "|",
                    round(
                        result.latency_ms / 1000,
                        3,
                    ),
                    "s",
                    flush=True,
                )

            except Exception as error:

                failures.append({
                    "query_id": record["query_id"],
                    "chunk_id": record["chunk_id"],
                    "error_type": type(error).__name__,
                    "error": str(error),
                })

                print(
                    "FAILED:",
                    record["query_id"],
                    "|",
                    str(error),
                    flush=True,
                )

    elapsed = (
        time.perf_counter() - start
    )

    report = {
        "judge_version": JUDGE_VERSION,

        "scope": "development_recovery_benchmark",

        "label_source": "provisional_ai",

        "human_validated": False,

        "model_digest": model_digest,

        "review_queue_sha256": queue_hash,

        "total_queue_records": total_queue_records,

        "attempted_records": len(records),

        "validated_records": len(results),

        "failed_records": len(failures),

        "validation_rate": (
            len(results) / len(records)
        ),

        "relevance_distribution": dict(
            Counter(
                str(row["relevance"])
                for row in results
            )
        ),

        "selected_evidence_spans": sum(
            len(row["evidence"])
            for row in results
        ),

        "end_to_end_latency": summarize_latency([
            row["latency_ms"]
            for row in results
        ]),

        "segmentation_latency": summarize_latency([
            row["segmentation_latency_ms"]
            for row in results
        ]),

        "resolution_latency": summarize_latency([
            row["resolution_latency_ms"]
            for row in results
        ]),

        "total_prompt_tokens": sum(
            row["prompt_tokens"]
            for row in results
        ),

        "total_completion_tokens": sum(
            row["completion_tokens"]
            for row in results
        ),

        "total_seconds": elapsed,

        "v2_checkpoint_modified": False,

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "results": results,

        "failures": failures,
    }

    write_json(
        output,
        report,
    )

    summary = {
        key: value
        for key, value in report.items()
        if key not in {"results", "failures"}
    }

    print("\nBENCHMARK SUMMARY")

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print("\nOutput:", output)

    return report


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    if args.limit < 1:

        parser.error(
            "--limit must be positive"
        )

    report = run_benchmark(
        limit=args.limit
    )

    if report["failed_records"]:

        raise SystemExit(2)


if __name__ == "__main__":

    main()
