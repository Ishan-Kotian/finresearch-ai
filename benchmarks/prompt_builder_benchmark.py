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
)

from research.prompt_builder import (
    FinancialPromptBuilder,
    validate_prompt_integrity,
)


OUTPUT_PATH = Path(
    "data/evaluation/reports/"
    "prompt_builder_benchmark.json"
)


def main():

    understanding = (
        FinancialQueryUnderstanding()
    )

    router = FinancialRetrievalRouter()

    context_builder = FinancialContextBuilder()

    builder = FinancialPromptBuilder(
        token_counter=context_builder.token_counter
    )

    questions = [
        "Analyze NVIDIA data center demand",
        "Explain Apple supply chain risks",
        "Analyze Microsoft cloud investments",
        "Explain Alphabet advertising revenue",
        "Analyze AMD competitive position",
        "Compare NVIDIA and AMD revenue",
        "Compare Apple and Microsoft profitability",
        "Compare Microsoft and Alphabet AI investments",
    ]

    inputs = []

    print("Preparing financial contexts...")

    for question in questions:

        plan = understanding.understand(
            ResearchRequest(
                question=question,
                mode="fast",
                top_k=5,
            )
        )

        retrieval = router.retrieve(plan)

        context = context_builder.build(
            retrieval
        )

        inputs.append((plan, context))

    records = []

    start = time.perf_counter()

    for repetition in range(5):

        for plan, context in inputs:

            t0 = time.perf_counter()

            try:

                prompt = builder.build(
                    plan,
                    context,
                )

                integrity = (
                    validate_prompt_integrity(
                        prompt
                    )
                )

                records.append({
                    "question": plan.original_question,
                    "repetition": repetition + 1,
                    "status": "success",
                    "latency_ms": (
                        time.perf_counter() - t0
                    ) * 1000,
                    "prompt_tokens": (
                        prompt.prompt_tokens
                    ),
                    "schema_tokens": (
                        prompt.schema_tokens
                    ),
                    "estimated_input_tokens": (
                        prompt.estimated_input_tokens
                    ),
                    "remaining_tokens": (
                        prompt.remaining_context_tokens
                    ),
                    "evidence_count": len(
                        prompt.evidence_ids
                    ),
                    "integrity_passed": integrity,
                })

            except ValueError as exc:

                records.append({
                    "question": plan.original_question,
                    "repetition": repetition + 1,
                    "status": "rejected",
                    "error": str(exc),
                    "latency_ms": (
                        time.perf_counter() - t0
                    ) * 1000,
                })

    successful = [
        item for item in records
        if item["status"] == "success"
    ]

    rejected = [
        item for item in records
        if item["status"] == "rejected"
    ]

    latencies = [
        item["latency_ms"]
        for item in successful
    ]

    report = {
        "total_requests": len(records),

        "successful_prompts": len(successful),

        "rejected_prompts": len(rejected),

        "context_overflow_rejections": sum(
            "Context overflow" in item["error"]
            for item in rejected
        ),

        "success_rate": (
            len(successful) / len(records)
        ),

        "mean_latency_ms": (
            float(np.mean(latencies))
            if latencies else None
        ),

        "p95_latency_ms": (
            float(np.percentile(latencies, 95))
            if latencies else None
        ),

        "average_input_tokens": (
            float(np.mean([
                item["estimated_input_tokens"]
                for item in successful
            ]))
            if successful else None
        ),

        "integrity_failures": sum(
            not item["integrity_passed"]
            for item in successful
        ),

        "total_seconds": (
            time.perf_counter() - start
        ),

        "llm_calls": 0,

        "records": records,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2)
    )

    print("\nFINANCIAL PROMPT BENCHMARK")

    for key, value in report.items():

        if key != "records":

            print(key, ":", value)

    print("\nREPORT:", OUTPUT_PATH)


if __name__ == "__main__":

    main()
