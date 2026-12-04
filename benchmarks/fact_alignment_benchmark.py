import json
import time

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from verification.fact_alignment import (
    FinancialFactAlignmentEngine,
)


OUTPUT_PATH = Path(
    "data/evaluation/reports/"
    "fact_alignment_benchmark.json"
)


CASES = [

    (
        "metric_binding",
        "Revenue was $30 billion.",
        "Revenue was $30 billion and "
        "operating income was $18 billion.",
        "matched",
    ),

    (
        "metric_swapping",
        "Revenue was $18 billion.",
        "Revenue was $30 billion and "
        "operating income was $18 billion.",
        "mismatched",
    ),

    (
        "metric_swapping",
        "Operating income was $30 billion.",
        "Revenue was $30 billion and "
        "operating income was $18 billion.",
        "mismatched",
    ),

    (
        "unit_conversion",
        "Revenue was $500 million.",
        "Revenue was $0.5 billion.",
        "matched",
    ),

    (
        "unit_mismatch",
        "Revenue was $5 million.",
        "Revenue was $5 billion.",
        "mismatched",
    ),

    (
        "currency_mismatch",
        "Revenue was USD 5 billion.",
        "Revenue was EUR 5 billion.",
        "mismatched",
    ),

    (
        "fiscal_year",
        "Revenue was $5 billion in FY2025.",
        "Revenue was $5 billion in fiscal year 2025.",
        "matched",
    ),

    (
        "fiscal_year_mismatch",
        "Revenue was $5 billion in FY2025.",
        "Revenue was $5 billion in FY2024.",
        "mismatched",
    ),

    (
        "quarter_mismatch",
        "Revenue was $5 billion in Q1.",
        "Revenue was $5 billion in Q2.",
        "mismatched",
    ),

    (
        "growth_direction",
        "Revenue increased by 15%.",
        "Revenue grew by 15%.",
        "matched",
    ),

    (
        "growth_direction_mismatch",
        "Revenue increased by 15%.",
        "Revenue declined by 15%.",
        "mismatched",
    ),

    (
        "percentage_conversion",
        "Gross margin increased by 2 percentage points.",
        "Gross margin increased by 200 bps.",
        "matched",
    ),

    (
        "percentage_mismatch",
        "Gross margin increased by 2%.",
        "Gross margin increased by 200 bps.",
        "mismatched",
    ),

    (
        "metric_synonym",
        "Revenue was $5 billion.",
        "Net sales were $5 billion.",
        "matched",
    ),

    (
        "ambiguous_period",
        "Revenue was $5 billion in FY2025.",
        "Revenue was $5 billion in FY2024 "
        "and $8 billion in FY2025.",
        "ambiguous",
    ),

    (
        "ambiguous_relationship",
        "Revenue and operating income were "
        "$5 billion and $2 billion, respectively.",
        "Revenue was $5 billion.",
        "ambiguous",
    ),

    (
        "non_numeric",
        "Demand increased significantly.",
        "Demand increased significantly.",
        "not_applicable",
    ),

    (
        "missing_period",
        "Revenue was $5 billion in FY2025.",
        "Revenue was $5 billion.",
        "mismatched",
    ),

    (
        "cash_flow_metric",
        "Free cash flow was $2 billion.",
        "Operating cash flow was $2 billion.",
        "mismatched",
    ),

    (
        "quarter_synonym",
        "Revenue was $5 billion in Q3.",
        "Revenue was $5 billion in the third quarter.",
        "matched",
    ),
]


def main():

    engine = FinancialFactAlignmentEngine()

    records = []

    latencies = []

    for repeat in range(10):

        for category, claim, evidence, expected in CASES:

            started = time.perf_counter()

            result = engine.verify_claim(
                SimpleNamespace(
                    claim=claim,
                    evidence_ids=["E001"],
                ),
                {"E001": evidence},
            )

            latency = (
                time.perf_counter() - started
            ) * 1000

            actual = result.status.value

            latencies.append(latency)

            records.append({

                "repeat": repeat + 1,

                "category": category,

                "claim": claim,

                "evidence": evidence,

                "expected": expected,

                "actual": actual,

                "correct": actual == expected,

                "latency_ms": latency,
            })

            if repeat == 0:

                print(
                    "PASS" if actual == expected
                    else "FAIL",
                    "|",
                    category,
                    "|",
                    actual,
                )

    correct = sum(
        record["correct"]
        for record in records
    )

    unsupported = [
        record
        for record in records
        if record["expected"] in {
            "mismatched",
            "ambiguous",
        }
    ]

    false_acceptances = sum(
        record["actual"] == "matched"
        for record in unsupported
    )

    summary = {

        "unique_cases": len(CASES),

        "total_requests": len(records),

        "correct_predictions": correct,

        "accuracy": correct / len(records),

        "false_acceptances": false_acceptances,

        "false_acceptance_rate": (
            false_acceptances / len(unsupported)
            if unsupported else None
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

        "p99_latency_ms": float(
            np.percentile(latencies, 99)
        ),

        "status_distribution": dict(
            Counter(
                record["actual"]
                for record in records
            )
        ),

        "records": records,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(summary, indent=2)
    )

    print("\nFACT ALIGNMENT BENCHMARK")

    for key, value in summary.items():

        if key != "records":

            print(key, ":", value)

    print("\nREPORT:", OUTPUT_PATH)


if __name__ == "__main__":

    main()
