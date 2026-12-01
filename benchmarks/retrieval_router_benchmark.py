import json
import time

from pathlib import Path

import numpy as np

from research.schemas import ResearchRequest

from research.query_understanding import (
    FinancialQueryUnderstanding,
)

from research.retrieval_router import (
    FinancialRetrievalRouter,
)


OUTPUT_PATH = Path(
    "data/evaluation/reports/"
    "retrieval_router_benchmark.json"
)


def summarize(records):

    latencies = [
        record["latency_ms"]
        for record in records
    ]

    return {
        "requests": len(records),
        "mean_ms": float(np.mean(latencies)),
        "p50_ms": float(
            np.percentile(latencies, 50)
        ),
        "p95_ms": float(
            np.percentile(latencies, 95)
        ),
        "p99_ms": float(
            np.percentile(latencies, 99)
        ),
        "max_ms": float(np.max(latencies)),
        "empty_responses": sum(
            record["results"] == 0
            for record in records
        ),
        "missing_company_responses": sum(
            bool(record["missing_companies"])
            for record in records
        ),
        "average_results": float(
            np.mean([
                record["results"]
                for record in records
            ])
        ),
    }


def main():

    understanding = (
        FinancialQueryUnderstanding()
    )

    router = FinancialRetrievalRouter()

    questions = {
        "single_company": [
            "Analyze NVIDIA data center revenue",
            "Analyze Apple supply chain risks",
            "Analyze Microsoft cloud revenue",
        ],
        "multi_company": [
            "Compare NVIDIA and AMD revenue",
            "Compare Apple and Microsoft profitability",
            "Compare Microsoft and Alphabet AI investments",
        ],
    }

    groups = {}

    all_records = []

    start = time.perf_counter()

    for mode in ["fast", "deep"]:

        warmup = understanding.understand(
            ResearchRequest(
                question=questions[
                    "single_company"
                ][0],
                mode=mode,
            )
        )

        router.retrieve(warmup)

        for scope, queries in questions.items():

            records = []

            for repetition in range(3):

                for question in queries:

                    plan = understanding.understand(
                        ResearchRequest(
                            question=question,
                            mode=mode,
                            top_k=6,
                        )
                    )

                    response = router.retrieve(plan)

                    record = {
                        "mode": mode,
                        "scope": scope,
                        "question": question,
                        "repetition": repetition + 1,
                        "latency_ms": (
                            response.total_latency_ms
                        ),
                        "results": response.total_results,
                        "missing_companies": (
                            response.missing_companies
                        ),
                    }

                    records.append(record)

                    all_records.append(record)

            group = f"{mode}_{scope}"

            groups[group] = summarize(records)

            print("\n", group.upper())

            print(
                json.dumps(
                    groups[group],
                    indent=2,
                )
            )

    report = {
        "benchmark_type": (
            "sequential_warm_retrieval"
        ),
        "total_requests": len(all_records),
        "groups": groups,
        "records": all_records,
        "total_elapsed_seconds": (
            time.perf_counter() - start
        ),
        "runtime_status": (
            router.get_runtime_status()
        ),
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2)
    )

    print("\nTOTAL REQUESTS:", len(all_records))

    print("REPORT:", OUTPUT_PATH)


if __name__ == "__main__":

    main()
