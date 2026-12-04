import json
import time

from pathlib import Path
from collections import Counter

import numpy as np

from agents.sec_schemas import SECResearchRequest

from agents.nodes.sec_research import SECResearchAgent


CASES = [

    (
        "What export control risks does NVIDIA disclose?",
        ["NVDA"],
        "2026-11-04",
    ),

    (
        "What does NVIDIA disclose about AI demand?",
        ["NVDA"],
        "2026-11-04",
    ),

    (
        "What supply chain risks does Apple disclose?",
        ["AAPL"],
        "2026-11-04",
    ),

    (
        "What are Apple's competitive risks?",
        ["AAPL"],
        "2026-11-04",
    ),

    (
        "What cloud infrastructure risks does Microsoft disclose?",
        ["MSFT"],
        "2026-11-04",
    ),

    (
        "What does Microsoft disclose about AI investments?",
        ["MSFT"],
        "2026-11-04",
    ),

    (
        "What regulatory risks does Alphabet disclose?",
        ["GOOGL"],
        "2026-11-04",
    ),

    (
        "What competitive risks does AMD disclose?",
        ["AMD"],
        "2026-11-04",
    ),

    (
        "Compare NVIDIA and AMD competitive risks",
        ["NVDA", "AMD"],
        "2026-11-04",
    ),

    (
        "What business risks did Apple disclose?",
        ["AAPL"],
        "2025-06-30",
    ),
]


def main():

    started = time.perf_counter()

    agent = SECResearchAgent()

    records = []

    statuses = Counter()

    latencies = []

    for question, tickers, cutoff in CASES:

        response = agent.research(

            SECResearchRequest(

                question=question,

                tickers=tickers,

                as_of=cutoff,

                mode="fast",
            )
        )

        statuses[response.status.value] += 1

        latencies.append(
            response.telemetry.total_latency_ms
        )

        records.append(
            response.model_dump(mode="json")
        )

        print(

            question,

            "| status:", response.status.value,

            "| claims:", len(response.claims),

            "| sources:", len(response.sources),

            "| latency:", round(
                response.telemetry.total_latency_ms,
                2,
            ),
        )

    total = len(records)

    substantive = sum(

        bool(record["claims"])

        for record in records
    )

    report = {

        "total_requests": total,

        "status_distribution": dict(statuses),

        "requests_with_verified_claims": substantive,

        "verified_evidence_rate": substantive / total,

        "total_verified_claims": sum(

            len(record["claims"])

            for record in records
        ),

        "total_sources": sum(

            len(record["sources"])

            for record in records
        ),

        "detected_cutoff_violations": sum(

            record["telemetry"]["cutoff_violations"]

            for record in records
        ),

        "detected_scope_violations": sum(

            record["telemetry"]["scope_violations"]

            for record in records
        ),

        "detected_citation_violations": sum(

            record["telemetry"]["citation_violations"]

            for record in records
        ),

        "published_future_sources": sum(

            source["filing_date"] > record["as_of"]

            for record in records

            for source in record["sources"]
        ),

        "published_scope_violations": sum(

            source["ticker"] not in record["tickers"]

            for record in records

            for source in record["sources"]
        ),

        "mean_latency_ms": float(
            np.mean(latencies)
        ),

        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),

        "elapsed_seconds": round(

            time.perf_counter() - started,

            4,
        ),
    }

    root = Path("data/agents")

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    (root / "sec_agent_benchmark.json").write_text(
        json.dumps(report, indent=2)
    )

    (root / "sec_agent_benchmark_records.json").write_text(
        json.dumps(records, indent=2)
    )

    print("\nFINRESEARCH AI — SEC AGENT BENCHMARK")

    print(json.dumps(report, indent=2))

    if (

        report["published_future_sources"]

        or report["published_scope_violations"]
    ):

        raise RuntimeError(
            "Published evidence integrity violation"
        )


if __name__ == "__main__":

    main()
