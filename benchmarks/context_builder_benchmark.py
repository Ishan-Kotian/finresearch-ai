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

from research.context_builder import (
    FinancialContextBuilder,
    validate_context_integrity,
)


OUTPUT_PATH = Path(
    "data/evaluation/reports/"
    "context_builder_benchmark.json"
)


def main():

    understanding = FinancialQueryUnderstanding()

    router = FinancialRetrievalRouter()

    builder = FinancialContextBuilder()

    questions = [
        "Analyze NVIDIA semiconductor demand",
        "Explain Apple supply chain risks",
        "Analyze Microsoft cloud investments",
        "Explain Alphabet advertising revenue",
        "Analyze AMD competitive position",
        "Compare NVIDIA and AMD revenue",
        "Compare Apple and Microsoft profitability",
        "Compare Microsoft and Alphabet AI investments",
    ]

    retrievals = []

    print("Preparing retrieval responses...")

    for question in questions:

        plan = understanding.understand(
            ResearchRequest(
                question=question,
                mode="fast",
                top_k=8,
            )
        )

        retrievals.append(
            router.retrieve(plan)
        )

    # Warm up tokenizer.
    builder.build(retrievals[0])

    records = []

    start = time.perf_counter()

    for repetition in range(5):

        for retrieval in retrievals:

            context = builder.build(retrieval)

            integrity = validate_context_integrity(
                context
            )

            records.append({
                "question": context.question,
                "repetition": repetition + 1,
                "companies": context.tickers,
                "retrieved": context.total_retrieved,
                "selected": context.total_selected,
                "excluded": len(
                    context.excluded_evidence_ids
                ),
                "context_tokens": context.context_tokens,
                "budget_tokens": (
                    context.budget.available_evidence_tokens
                ),
                "latency_ms": context.latency_ms,
                "missing_companies": context.missing_companies,
                "insufficient_context": context.insufficient_context,
                "integrity_passed": integrity,
            })

    elapsed = time.perf_counter() - start

    latencies = [
        record["latency_ms"]
        for record in records
    ]

    report = {
        "total_requests": len(records),
        "mean_latency_ms": float(
            np.mean(latencies)
        ),
        "p50_latency_ms": float(
            np.percentile(latencies, 50)
        ),
        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),
        "p99_latency_ms": float(
            np.percentile(latencies, 99)
        ),
        "average_context_tokens": float(
            np.mean([
                item["context_tokens"]
                for item in records
            ])
        ),
        "average_selected_passages": float(
            np.mean([
                item["selected"]
                for item in records
            ])
        ),
        "budget_violations": sum(
            item["context_tokens"]
            > item["budget_tokens"]
            for item in records
        ),
        "missing_company_responses": sum(
            bool(item["missing_companies"])
            for item in records
        ),
        "insufficient_context_responses": sum(
            item["insufficient_context"]
            for item in records
        ),
        "integrity_failures": sum(
            not item["integrity_passed"]
            for item in records
        ),
        "total_seconds": elapsed,
        "records": records,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2)
    )

    print("\nCONTEXT BUILDER BENCHMARK")

    for key, value in report.items():

        if key != "records":

            print(key, ":", value)

    print("\nREPORT:", OUTPUT_PATH)


if __name__ == "__main__":

    main()
