import json
import time

from pathlib import Path
from collections import Counter

import numpy as np

from research.schemas import ResearchRequest

from research.verified_rag_engine import (
    VerifiedFinancialRAGEngine,
)


QUESTIONS = [
    "Explain NVIDIA data center revenue growth.",
    "Analyze Apple iPhone revenue.",
    "Explain Microsoft cloud revenue growth.",
    "Analyze Alphabet advertising revenue.",
    "Explain AMD data center performance.",
    "Compare NVIDIA and AMD revenue performance.",
    "Compare Microsoft and Alphabet AI strategies.",
    "What is NVIDIA's current stock price?",
    "Analyze revenue.",
]


def main():

    records = []

    with VerifiedFinancialRAGEngine() as engine:

        for mode in ["fast", "deep"]:

            for question in QUESTIONS:

                started = time.perf_counter()

                response = engine.research(
                    ResearchRequest(
                        question=question,
                        mode=mode,
                        top_k=5,
                    )
                )

                latency = (
                    time.perf_counter() - started
                ) * 1000

                telemetry = response.verification_telemetry

                source_ids = {
                    source.evidence_id
                    for source in response.sources
                }

                citation_ids = {
                    eid
                    for claim in response.claims
                    for eid in claim.evidence_ids
                }

                records.append({
                    "question": question,
                    "mode": mode,
                    "status": response.status,
                    "latency_ms": latency,
                    "citation_integrity": source_ids == citation_ids,
                    "total_claims": telemetry.total_claims,
                    "accepted_claims": telemetry.accepted_claims,
                    "verification_failed": telemetry.verification_failed,
                    "verification_latency_ms":
                        telemetry.verification_latency_ms,
                    "verification_performed":
                        response.verification_performed,
                    "response": response.model_dump(mode="json"),
                })

                print(
                    mode,
                    "|",
                    response.status,
                    "|",
                    f"{latency / 1000:.2f}s",
                    "|",
                    f"{telemetry.accepted_claims}/"
                    f"{telemetry.total_claims} claims",
                    "|",
                    question,
                    flush=True,
                )

    summaries = {}

    for mode in ["fast", "deep"]:

        rows = [
            row for row in records
            if row["mode"] == mode
        ]

        verified = [
            row for row in rows
            if row["verification_performed"]
        ]

        total = sum(row["total_claims"] for row in rows)

        accepted = sum(
            row["accepted_claims"] for row in rows
        )

        summaries[mode] = {
            "requests": len(rows),
            "status_distribution": dict(
                Counter(row["status"] for row in rows)
            ),
            "mean_latency_ms": float(
                np.mean([row["latency_ms"] for row in rows])
            ),
            "p95_latency_ms": float(
                np.percentile(
                    [row["latency_ms"] for row in rows],
                    95,
                )
            ),
            "mean_verification_latency_ms": (
                float(np.mean([
                    row["verification_latency_ms"]
                    for row in verified
                ]))
                if verified else None
            ),
            "total_claims": total,
            "accepted_claims": accepted,
            "acceptance_rate": accepted / total if total else None,
            "verification_failures": sum(
                row["verification_failed"] for row in rows
            ),
            "citation_integrity_violations": sum(
                not row["citation_integrity"] for row in rows
            ),
        }

    report = {
        "total_requests": len(records),
        "summaries": summaries,
        "records": records,
    }

    path = Path(
        "data/evaluation/reports/verified_rag_benchmark.json"
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(json.dumps(report, indent=2))

    print("\nVERIFIED RAG BENCHMARK")
    print(json.dumps(summaries, indent=2))
    print("\nREPORT:", path)


if __name__ == "__main__":

    main()
