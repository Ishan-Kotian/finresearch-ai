import json
import time

from pathlib import Path
from collections import Counter

from verification.schemas import EvidenceVerification

from verification.aggregation_policy import (
    aggregate_evidence,
)


ROOT = Path("data/evaluation/reports")

INPUT = ROOT / "verification_diagnostics_baseline.json"

OUTPUT = ROOT / "aggregation_benchmark.json"


def main():

    baseline = json.loads(INPUT.read_text())

    old_counts = Counter()
    new_counts = Counter()
    transitions = Counter()

    records = []

    started = time.perf_counter()

    for record in baseline["records"]:

        semantic = record["semantic"]

        evidence_results = [

            EvidenceVerification.model_validate(item)

            for item in semantic["evidence_results"]
        ]

        decision = aggregate_evidence(evidence_results)

        old = semantic["status"]

        new = decision.status.value

        old_counts[old] += 1

        new_counts[new] += 1

        transitions[f"{old} -> {new}"] += 1

        records.append({

            "question": record["question"],

            "claim": record["claim"],

            "previous_status": old,

            "new_status": new,

            "changed": old != new,

            "numeric_status": record["numeric"]["status"],

            "fact_status": record["fact_alignment"]["status"],

            "decision": decision.model_dump(mode="json"),
        })

        if old != new:

            print("\nCLAIM:", record["claim"])

            print("PREVIOUS:", old)

            print("NEW:", new)

            print(
                "SUPPORT:",
                decision.supporting_evidence_ids,
            )

            print(
                "NUMERIC:",
                record["numeric"]["status"],
            )

            print(
                "FACT:",
                record["fact_alignment"]["status"],
            )

    total = len(records)

    if total == 0:
        raise ValueError("No diagnostic records found")

    report = {

        "total_claims": total,

        "previous_distribution": dict(old_counts),

        "new_distribution": dict(new_counts),

        "previous_support_rate":
            old_counts["supported"] / total,

        "new_support_rate":
            new_counts["supported"] / total,

        "changed_claims": sum(
            row["changed"] for row in records
        ),

        "transitions": dict(transitions),

        "elapsed_ms":
            (time.perf_counter() - started) * 1000,

        "records": records,
    }

    OUTPUT.write_text(json.dumps(report, indent=2))

    print("\nAGGREGATION BENCHMARK")

    for key, value in report.items():

        if key != "records":

            print(key, ":", value)

    print("\nREPORT:", OUTPUT)


if __name__ == "__main__":

    main()
