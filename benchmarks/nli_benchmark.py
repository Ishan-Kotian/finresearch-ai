import json
import time

from collections import Counter

import numpy as np

from config.settings import NLI_REPORT_PATH

from verification.nli_engine import (
    FinancialNLIEngine,
)


CASES = [

    (
        "Revenue increased by 14% in 2024.",
        "Revenue grew in 2024.",
        "entailment",
    ),

    (
        "Revenue increased by 14% in 2024.",
        "Revenue declined in 2024.",
        "contradiction",
    ),

    (
        "Revenue increased by 14% in 2024.",
        "Revenue will double in 2027.",
        "neutral",
    ),

    (
        "Annual revenue was $25.8 billion.",
        "Annual revenue was $25.8 million.",
        "contradiction",
    ),

    (
        "Annual revenue was $25.8 billion.",
        "Annual revenue was $25.8 billion.",
        "entailment",
    ),

    (
        "Gross margin increased from 50% to 55%.",
        "Gross margin increased by five percentage points.",
        "entailment",
    ),

    (
        "Gross margin increased from 50% to 55%.",
        "Gross margin declined.",
        "contradiction",
    ),

    (
        "Gross margin increased from 50% to 55%.",
        "The company acquired its largest competitor.",
        "neutral",
    ),

    (
        "Operating income declined by 10%.",
        "Operating income increased by 10%.",
        "contradiction",
    ),

    (
        "The company invested in AI infrastructure.",
        "The company invested in artificial intelligence.",
        "entailment",
    ),

    (
        "The company invested in AI infrastructure.",
        "AI investments generated $10 billion in profit.",
        "neutral",
    ),

    (
        "Revenue increased by 20% in fiscal 2025.",
        "Revenue increased by 20% in fiscal 2024.",
        "neutral",
    ),

    (
        "Capital expenditure was $5 billion.",
        "Capital expenditure was $500 million.",
        "contradiction",
    ),

    (
        "Operating cash flow was $10 billion.",
        "The company generated $10 billion in operating cash flow.",
        "entailment",
    ),

    (
        "The company faces supply chain risks.",
        "The company will become insolvent next year.",
        "neutral",
    ),
]


def main():

    engine = FinancialNLIEngine()

    pairs = [
        (premise, hypothesis)
        for premise, hypothesis, _ in CASES
    ]

    started = time.perf_counter()

    predictions = engine.predict(pairs)

    batch_seconds = (
        time.perf_counter() - started
    )

    records = []

    confusion = Counter()

    for case, prediction in zip(
        CASES,
        predictions,
    ):

        premise, hypothesis, expected = case

        actual = prediction.label.value

        correct = actual == expected

        confusion[(expected, actual)] += 1

        records.append({

            "premise": premise,

            "hypothesis": hypothesis,

            "expected": expected,

            "predicted": actual,

            "correct": correct,

            "scores": prediction.model_dump(
                mode="json"
            ),
        })

        print(
            f"{'PASS' if correct else 'FAIL'}"
            f" | Expected: {expected}"
            f" | Actual: {actual}"
        )

        print("CLAIM:", hypothesis)

    latencies = []

    for _ in range(3):

        for pair in pairs[:5]:

            started = time.perf_counter()

            engine.predict([pair])

            latencies.append(
                (
                    time.perf_counter() - started
                ) * 1000
            )

    correct = sum(
        record["correct"]
        for record in records
    )

    report = {

        "model": engine.get_model_info(),

        "total_cases": len(records),

        "correct_predictions": correct,

        "accuracy": correct / len(records),

        "batch_seconds": batch_seconds,

        "pairs_per_second": (
            len(records) / batch_seconds
        ),

        "mean_single_pair_latency_ms": float(
            np.mean(latencies)
        ),

        "p95_single_pair_latency_ms": float(
            np.percentile(latencies, 95)
        ),

        "confusion_matrix": {

            expected: {

                actual: confusion[
                    (expected, actual)
                ]

                for actual in [
                    "entailment",
                    "neutral",
                    "contradiction",
                ]
            }

            for expected in [
                "entailment",
                "neutral",
                "contradiction",
            ]
        },

        "records": records,
    }

    NLI_REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    NLI_REPORT_PATH.write_text(
        json.dumps(report, indent=2)
    )

    print("\nFINANCIAL NLI BENCHMARK")

    for key, value in report.items():

        if key not in {
            "records",
            "model",
        }:

            print(key, ":", value)

    print("\nREPORT:", NLI_REPORT_PATH)


if __name__ == "__main__":

    main()
