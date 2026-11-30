import json
import time

from collections import Counter
from datetime import datetime, timezone

import numpy as np

from evaluation.batch_judge import (
    OUTPUT_DIR,
    load_candidate_pool,
    select_records,
    calculate_hash,
    write_json,
)

from evaluation.llm_judge_v2 import (
    FinancialLLMJudgeV2,
    JUDGE_VERSION,
)

from config.settings import EVALUATION_POOL_PATH


def summarize_latency(values):

    if not values:
        return None

    return {
        "mean_ms": float(np.mean(values)),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "max_ms": float(np.max(values)),
    }


def main():

    output_dir = (
        OUTPUT_DIR / "pilot_v2"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir / "benchmark_report.json"
    )

    if output_path.exists():

        raise FileExistsError(
            "V2 benchmark already exists. "
            "Archive it before rerunning."
        )

    pool = load_candidate_pool()

    pilot = select_records(
        pool,
        "pilot",
    )

    records = pilot.to_dict(
        orient="records"
    )

    results = []

    failures = []

    methods = Counter()

    grades = Counter()

    start = time.perf_counter()

    print("=" * 60)
    print("FINRESEARCH AI — JUDGE V2 BENCHMARK")
    print("=" * 60)

    print("Total passages:", len(records))
    print("Judge version:", JUDGE_VERSION)

    with FinancialLLMJudgeV2() as judge:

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

                methods[
                    result.grounding_method
                ] += 1

                grades[
                    str(result.relevance)
                ] += 1

                print(
                    f"[{index}/{len(records)}]",
                    result.query_id,
                    "| Grade:", result.relevance,
                    "|", result.grounding_method,
                    "|",
                    round(
                        result.latency_ms / 1000,
                        3,
                    ),
                    "s",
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
                )

    elapsed = (
        time.perf_counter() - start
    )

    report = {
        "judge_version": JUDGE_VERSION,
        "model_digest": model_digest,
        "pool_sha256": calculate_hash(
            EVALUATION_POOL_PATH
        ),
        "scope": "development_pilot",
        "total_records": len(records),
        "validated_records": len(results),
        "failed_records": len(failures),
        "validation_rate": (
            len(results) / len(records)
        ),
        "grounding_methods": dict(methods),
        "relevance_distribution": dict(grades),
        "total_seconds": elapsed,
        "successful_judgments_per_second": (
            len(results) / elapsed
        ),
        "end_to_end_latency": summarize_latency([
            row["latency_ms"]
            for row in results
        ]),
        "grounding_latency": summarize_latency([
            row["grounding_latency_ms"]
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
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "results": results,
        "failures": failures,
    }

    write_json(
        output_path,
        report,
    )

    summary = {
        key: value
        for key, value in report.items()
        if key not in {
            "results",
            "failures",
        }
    }

    print("\nBENCHMARK SUMMARY")

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print("\nOutput:", output_path)


if __name__ == "__main__":

    main()
