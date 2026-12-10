import json
import statistics
from pathlib import Path

from agents.competitor_schemas import (
    CompetitorAgentRequest,
    CompetitorSecurityContext,
)

from agents.nodes.competitor_analyst import (
    CompetitorAnalystAgent,
)

from competitor.unified_schemas import (
    UnifiedCompetitorRequest,
)


CUTOFF = "2026-11-04"


def build_request(target, peer, year):

    return UnifiedCompetitorRequest(

        question=f"Compare {target} and {peer} in {year}.",

        target=target,

        peers=[peer],

        as_of=CUTOFF,

        financial={

            "tickers": [target, peer],

            "fiscal_year": year,

            "as_of": CUTOFF,

            "metrics": ["revenue"],
        },

        market={

            "target": target,

            "peers": [peer],

            "start_date": f"{year}-01-01",

            "end_date": f"{year}-12-31",

            "as_of": CUTOFF,
        },
    )


def main():

    agent = CompetitorAnalystAgent()

    cases = []

    for target, peer in [

        ("NVDA", "AMD"),

        ("AMD", "NVDA"),

        ("MSFT", "GOOGL"),

        ("GOOGL", "MSFT"),
    ]:

        for year in [2024, 2025]:

            research = build_request(
                target,
                peer,
                year,
            )

            cases.append((

                research,

                (target, peer),

                CUTOFF,

                {"success", "partial"},
            ))

    research = build_request(
        "NVDA",
        "AMD",
        2025,
    )

    cases.extend([

        (
            research,
            ("NVDA", "MSFT"),
            CUTOFF,
            {"blocked"},
        ),

        (
            research,
            ("NVDA", "AMD"),
            "2026-11-03",
            {"blocked"},
        ),

        (
            research,
            ("MSFT", "GOOGL"),
            CUTOFF,
            {"blocked"},
        ),
    ])

    records = []

    for research, scope, cutoff, expected in cases:

        request = CompetitorAgentRequest(

            research=research,

            context=CompetitorSecurityContext(

                allowed_tickers=scope,

                as_of=cutoff,
            ),
        )

        result = agent.research(request)

        status = result.status.value

        passed = status in expected

        if expected == {"blocked"}:

            passed = (

                passed

                and result.telemetry.engine_calls == 0

                and result.data is None
            )

        else:

            passed = (

                passed

                and result.data is not None

                and result.telemetry.validation_performed

                and result.telemetry.engine_calls == 1

                and result.data.coverage.coverage_ratio == 1
            )

        records.append({

            "target": research.target,

            "peers": research.peers,

            "expected": sorted(expected),

            "actual": status,

            "passed": passed,

            "engine_calls":
                result.telemetry.engine_calls,

            "routing_llm_calls":
                result.telemetry.routing_llm_calls,

            "latency_ms":
                result.telemetry.total_latency_ms,

            "payload_bytes":
                result.telemetry.payload_bytes,
        })

    latencies = [

        row["latency_ms"]

        for row in records

        if row["expected"] != ["blocked"]
    ]

    passed = sum(
        row["passed"]
        for row in records
    )

    report = {

        "total_cases": len(records),

        "passed_cases": passed,

        "failed_cases": len(records) - passed,

        "acceptance_rate": passed / len(records),

        "routing_llm_calls": sum(

            row["routing_llm_calls"]

            for row in records
        ),

        "mean_valid_latency_ms":
            statistics.mean(latencies),

        "p95_valid_latency_ms":
            statistics.quantiles(

                latencies,

                n=100,

                method="inclusive",
            )[94],

        "records": records,
    }

    output = Path(

        "data/agents/"

        "competitor_agent_benchmark.json"
    )

    output.parent.mkdir(

        parents=True,

        exist_ok=True,
    )

    output.write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))

    if passed != len(records):

        raise SystemExit(
            "Competitor agent acceptance failed"
        )


if __name__ == "__main__":
    main()
