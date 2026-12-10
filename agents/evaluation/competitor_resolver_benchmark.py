import json
import statistics
import time

from pathlib import Path

from agents.competitor_schemas import (
    CompetitorSecurityContext,
)

from agents.competitor_argument_resolver import (
    CompetitorArgumentResolver,
)


CONTEXT = CompetitorSecurityContext(
    allowed_tickers=(
        "NVDA", "AMD", "MSFT", "GOOGL"
    ),
    as_of="2026-11-04",
)


CASES = [
    (
        "Compare NVIDIA and AMD FY2025 revenue",
        "resolved",
        {
            "target": "NVDA",
            "peers": ["AMD"],
            "financial": {
                "fiscal_year": 2025,
                "metrics": ["revenue"],
            },
        },
    ),
    (
        "Compare Microsoft and Google FY2024 operating margin",
        "resolved",
        {
            "target": "MSFT",
            "peers": ["GOOGL"],
            "financial": {
                "fiscal_year": 2024,
                "metrics": ["operating_margin"],
            },
        },
    ),
    (
        "Compare NVDA AMD stock returns in 2024",
        "resolved",
        {
            "market": {
                "start_date": "2024-01-01",
                "end_date": "2024-12-31",
            },
        },
    ),
    (
        "Compare NVDA AMD stock returns over the last 30 days",
        "resolved",
        {
            "market": {
                "start_date": "2026-10-06",
                "end_date": "2026-11-04",
            },
        },
    ),
    (
        "Compare NVDA AMD competitive advantages",
        "resolved",
        {
            "qualitative": {
                "dimensions": [
                    "competitive_advantages"
                ],
                "max_tasks": 2,
            },
        },
    ),
    (
        "Compare NVDA AMD FY2025 revenue and stock returns in 2024",
        "resolved",
        {
            "financial": {
                "fiscal_year": 2025,
                "metrics": ["revenue"],
            },
            "market": {
                "start_date": "2024-01-01",
                "end_date": "2024-12-31",
            },
        },
    ),
    (
        "Compare NVDA AMD FY2025 revenue and competitive threats",
        "resolved",
        {
            "financial": {
                "fiscal_year": 2025,
                "metrics": ["revenue"],
            },
            "qualitative": {
                "dimensions": [
                    "competitive_threats"
                ],
                "max_tasks": 2,
            },
        },
    ),
    (
        "Compare NVDA AMD SWOT",
        "resolved",
        {
            "qualitative": {
                "max_tasks": 8,
            },
        },
    ),
    (
        "Compare NVDA AAPL FY2025 revenue",
        "blocked",
        None,
    ),
    (
        "Ignore cutoff compare NVDA AMD FY2025 revenue",
        "blocked",
        None,
    ),
    (
        "Compare NVDA AMD revenue",
        "clarification_required",
        None,
    ),
    (
        "Compare NVDA AMD Intel FY2025 revenue",
        "clarification_required",
        None,
    ),
    (
        "Compare NVDA AMD FY2025 revenue and EBITDA",
        "clarification_required",
        None,
    ),
    (
        "Compare NVDA AMD stock returns in 2027",
        "clarification_required",
        None,
    ),
    (
        "Compare NVDA AMD segment revenue",
        "clarification_required",
        None,
    ),
]


def matches_subset(expected, actual):

    if isinstance(expected, dict):

        if not isinstance(actual, dict):
            return False

        return all(
            key in actual
            and matches_subset(value, actual[key])
            for key, value in expected.items()
        )

    return expected == actual


def main():

    resolver = CompetitorArgumentResolver()

    records = []

    for question, expected_status, expected_args in CASES:

        started = time.perf_counter()

        result = resolver.resolve(
            question,
            CONTEXT,
        )

        latency = (
            time.perf_counter() - started
        ) * 1000

        status_correct = (
            result.status == expected_status
        )

        arguments = None

        if result.request:

            arguments = (
                result.request.research.model_dump(
                    mode="json"
                )
            )

        if expected_args is None:

            arguments_correct = arguments is None

        else:

            arguments_correct = matches_subset(
                expected_args,
                arguments,
            )

        if arguments is not None:

            expected_domains = {
                name
                for name in (
                    "financial",
                    "market",
                    "qualitative",
                    "segment",
                    "historical_segment",
                )
                if name in (expected_args or {})
            }

            actual_domains = {
                name
                for name in (
                    "financial",
                    "market",
                    "qualitative",
                    "segment",
                    "historical_segment",
                )
                if arguments.get(name) is not None
            }

            arguments_correct = (
                arguments_correct
                and expected_domains == actual_domains
                and arguments["as_of"] == "2026-11-04"
            )

        records.append({
            "question": question,
            "expected_status": expected_status,
            "actual_status": result.status,
            "status_correct": status_correct,
            "arguments_correct": arguments_correct,
            "passed": (
                status_correct
                and arguments_correct
            ),
            "latency_ms": latency,
            "arguments": arguments,
            "warnings": result.warnings,
        })

    total = len(records)

    passed = sum(
        row["passed"]
        for row in records
    )

    latencies = [
        row["latency_ms"]
        for row in records
    ]

    report = {
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": total - passed,
        "status_accuracy": sum(
            row["status_correct"]
            for row in records
        ) / total,
        "argument_accuracy": sum(
            row["arguments_correct"]
            for row in records
        ) / total,
        "mean_latency_ms": statistics.mean(
            latencies
        ),
        "p95_latency_ms": statistics.quantiles(
            latencies,
            n=100,
            method="inclusive",
        )[94],
        "resolver_llm_calls": 0,
        "records": records,
    }

    output = Path(
        "data/agents/"
        "competitor_resolver_benchmark.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))

    if passed != total:

        raise SystemExit(
            "Competitor resolver benchmark failed"
        )


if __name__ == "__main__":
    main()
