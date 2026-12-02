import json
import time

from collections import Counter
from pathlib import Path

import numpy as np

from research.schemas import ResearchRequest

from research.rag_engine import FinancialRAGEngine


OUTPUT_PATH = Path(
    "data/evaluation/reports/"
    "rag_engine_benchmark.json"
)


QUESTIONS = [
    "Explain NVIDIA data center demand",
    "Analyze Apple manufacturing risks",
    "Explain Microsoft cloud infrastructure investments",
    "Analyze Alphabet advertising business",
    "Explain AMD competitive pressures",
    "Compare NVIDIA and AMD revenue",
]


def summarize(records):

    latencies = [
        item["total_latency_ms"]
        for item in records
    ]

    return {
        "requests": len(records),

        "status_distribution": dict(
            Counter(
                item["status"]
                for item in records
            )
        ),

        "mean_latency_ms": float(
            np.mean(latencies)
        ),

        "p50_latency_ms": float(
            np.percentile(latencies, 50)
        ),

        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),

        "average_retrieval_ms": float(
            np.mean([
                item["retrieval_ms"]
                for item in records
            ])
        ),

        "average_inference_ms": float(
            np.mean([
                item["inference_ms"]
                for item in records
            ])
        ),

        "average_prompt_tokens": float(
            np.mean([
                item["actual_prompt_tokens"]
                for item in records
            ])
        ),

        "average_completion_tokens": float(
            np.mean([
                item["completion_tokens"]
                for item in records
            ])
        ),

        "average_claims": float(
            np.mean([
                item["claims"]
                for item in records
            ])
        ),

        "average_sources": float(
            np.mean([
                item["sources"]
                for item in records
            ])
        ),

        "validation_failures": sum(
            item["status"] == "validation_failed"
            for item in records
        ),

        "generation_failures": sum(
            item["status"] == "generation_failed"
            for item in records
        ),

        "adaptive_reductions": sum(
            item["prompt_attempts"] > 1
            for item in records
        ),
    }


def main():

    records = []

    groups = {}

    start = time.perf_counter()

    with FinancialRAGEngine() as engine:

        for mode in ["fast", "deep"]:

            print("\nWARMING UP:", mode)

            warmup = engine.research(
                ResearchRequest(
                    question=QUESTIONS[0],
                    mode=mode,
                    top_k=5,
                )
            )

            print("WARMUP STATUS:", warmup.status)

            group_records = []

            for repetition in range(2):

                for question in QUESTIONS:

                    response = engine.research(
                        ResearchRequest(
                            question=question,
                            mode=mode,
                            top_k=5,
                        )
                    )

                    record = {
                        "question": question,
                        "mode": mode,
                        "repetition": repetition + 1,
                        "status": response.status,
                        "claims": len(response.claims),
                        "sources": len(response.sources),
                        "insufficient_evidence": (
                            response.insufficient_evidence
                        ),
                        **response.telemetry.model_dump(),
                    }

                    records.append(record)

                    group_records.append(record)

                    print(
                        mode,
                        response.status,
                        round(
                            response.telemetry
                            .total_latency_ms,
                            2,
                        ),
                        "ms",
                        "| Claims:",
                        len(response.claims),
                    )

            groups[mode] = summarize(
                group_records
            )

    report = {
        "benchmark_type": (
            "sequential_warm_end_to_end_rag"
        ),
        "total_requests": len(records),
        "groups": groups,
        "total_seconds": (
            time.perf_counter() - start
        ),
        "records": records,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2)
    )

    print("\nRAG BENCHMARK SUMMARY")

    print(json.dumps(groups, indent=2))

    print("\nTOTAL REQUESTS:", len(records))

    print("REPORT:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
