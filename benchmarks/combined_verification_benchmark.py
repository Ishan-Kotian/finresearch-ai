from verification.financial_nli_adapter import FinancialNLIAdapter

import json
import time

from pathlib import Path
from types import SimpleNamespace
from collections import Counter

import numpy as np

from verification.nli_engine import FinancialNLIEngine

from verification.claim_verifier import (
    FinancialClaimVerifier,
)

from verification.combined_verifier import (
    CombinedFinancialVerifier,
)


OUTPUT_PATH = Path(
    "data/evaluation/reports/"
    "combined_verification_benchmark.json"
)


CASES = [

    (
        "Revenue was $25.8 billion.",
        "Revenue was $25.8 billion.",
        True,
    ),

    (
        "Revenue was $25.8 billion.",
        "Revenue was $25.8 million.",
        False,
    ),

    (
        "Revenue increased by 14%.",
        "Revenue increased by 41%.",
        False,
    ),

    (
        "Revenue increased by 14%.",
        "Revenue grew by 14%.",
        True,
    ),

    (
        "Operating profit was $5 billion.",
        "Revenue was $5 billion.",
        False,
    ),

    (
        "Revenue declined by 10%.",
        "Revenue increased by 10%.",
        False,
    ),

    (
        "Revenue was $5 billion in FY2025.",
        "Revenue was $5 billion in FY2024.",
        False,
    ),

    (
        "Demand for AI infrastructure increased.",
        "Demand for AI infrastructure increased.",
        True,
    ),

    (
        "Demand for AI infrastructure increased.",
        "The company will double its revenue.",
        False,
    ),

    (
        "Capital expenditure was USD 5 billion.",
        "Capital expenditure was EUR 5 billion.",
        False,
    ),

    (
        "Gross margin improved by 100 bps.",
        "Gross margin improved by 1 percentage point.",
        True,
    ),

    (
        "Gross margin improved by 100 bps.",
        "Gross margin improved by 1%.",
        False,
    ),

    (
        "Operating cash flow was $500 million.",
        "Operating cash flow was $0.5 billion.",
        True,
    ),

    (
        "Revenue increased in the third quarter.",
        "Revenue increased in Q4.",
        False,
    ),

    (
        "The company faces supply chain risks.",
        "The company faces supply chain risks.",
        True,
    ),

    (
        "The company faces supply chain risks.",
        "The company has eliminated supply chain risks.",
        False,
    ),
]


def main():

    engine = FinancialNLIEngine(device="cpu")

    verifier = CombinedFinancialVerifier(
        FinancialClaimVerifier(FinancialNLIAdapter(engine))
    )

    records = []

    latencies = []

    # Warm-up request.

    engine.predict([
        ("Revenue increased.", "Revenue increased.")
    ])

    for evidence, claim, expected in CASES:

        started = time.perf_counter()

        report = verifier.verify(
            [
                SimpleNamespace(
                    claim=claim,
                    evidence_ids=["E001"],
                )
            ],
            {"E001": evidence},
        )

        latency = (
            time.perf_counter() - started
        ) * 1000

        latencies.append(latency)

        result = report.results[0]

        accepted = (
            result.decision.value == "accepted"
        )

        records.append({

            "evidence": evidence,

            "claim": claim,

            "expected_acceptance": expected,

            "actual_acceptance": accepted,

            "correct": expected == accepted,

            "latency_ms": latency,

            "verification_failed": (
                report.verification_failed
            ),

            "result": result.model_dump(
                mode="json"
            ),
        })

        print(
            "PASS" if expected == accepted else "FAIL",
            "|",
            result.decision.value,
            "|",
            claim,
        )

    tp = sum(
        r["expected_acceptance"]
        and r["actual_acceptance"]
        for r in records
    )

    fp = sum(
        not r["expected_acceptance"]
        and r["actual_acceptance"]
        for r in records
    )

    tn = sum(
        not r["expected_acceptance"]
        and not r["actual_acceptance"]
        for r in records
    )

    fn = sum(
        r["expected_acceptance"]
        and not r["actual_acceptance"]
        for r in records
    )

    summary = {

        "model": engine.get_model_info(),

        "total_cases": len(records),

        "accuracy": (
            (tp + tn) / len(records)
        ),

        "acceptance_precision": (
            tp / (tp + fp)
            if tp + fp else None
        ),

        "acceptance_recall": (
            tp / (tp + fn)
            if tp + fn else None
        ),

        "false_acceptance_rate": (
            fp / (fp + tn)
            if fp + tn else None
        ),

        "true_positives": tp,

        "false_positives": fp,

        "true_negatives": tn,

        "false_negatives": fn,

        "verification_failures": sum(
            r["verification_failed"]
            for r in records
        ),

        "mean_latency_ms": float(
            np.mean(latencies)
        ),

        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),

        "decision_distribution": dict(
            Counter(
                r["result"]["decision"]
                for r in records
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

    print("\nCOMBINED VERIFICATION BENCHMARK")

    for key, value in summary.items():

        if key not in {"records", "model"}:

            print(key, ":", value)

    print("\nREPORT:", OUTPUT_PATH)


if __name__ == "__main__":

    main()
