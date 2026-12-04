import json
import time

from collections import Counter
from pathlib import Path

import numpy as np

from agents.schemas import AgentResearchRequest

from agents.nodes.deterministic_financial import (
    DeterministicFinancialAgent,
)


CUTOFF = "2026-11-04"


CASES = [

    (
        "Compare NVIDIA and Microsoft FY2025 revenue",
        ["NVDA", "MSFT"],
        "compare_companies",
        {
            "metric": "revenue",
            "fiscal_year": 2025,
            "tickers": ["NVDA", "MSFT"],
        },
    ),

    (
        "Calculate Apple FY2025 annual revenue growth",
        ["AAPL"],
        "calculate_annual_growth",
        {
            "ticker": "AAPL",
            "metric": "revenue",
            "fiscal_year": 2025,
        },
    ),

    (
        "Retrieve Microsoft's FY2025 annual financial statement",
        ["MSFT"],
        "get_financial_statement",
        {
            "ticker": "MSFT",
            "fiscal_year": 2025,
        },
    ),

    (
        "Retrieve AMD FY2025 quarterly revenue",
        ["AMD"],
        "get_quarterly_financials",
        {
            "ticker": "AMD",
            "metric": "revenue",
            "fiscal_year": 2025,
        },
    ),

    (
        "Calculate AMD FY2025 Q3 year-over-year revenue growth",
        ["AMD"],
        "calculate_quarterly_growth",
        {
            "ticker": "AMD",
            "metric": "revenue",
            "fiscal_year": 2025,
            "quarter": 3,
            "comparison": "yoy",
        },
    ),

    (
        "Calculate NVIDIA trailing twelve-month revenue "
        "ending FY2025 Q4",
        ["NVDA"],
        "calculate_ttm",
        {
            "ticker": "NVDA",
            "metric": "revenue",
            "fiscal_year": 2025,
            "quarter": 4,
        },
    ),

    (
        "Reconcile Alphabet FY2025 annual revenue "
        "against its quarterly revenue",
        ["GOOGL"],
        "reconcile_financials",
        {
            "ticker": "GOOGL",
            "metric": "revenue",
            "fiscal_year": 2025,
        },
    ),

    (
        "Retrieve NVIDIA revenue from 2024-01-29 "
        "through 2025-01-26",
        ["NVDA"],
        "get_financial_metric",
        {
            "ticker": "NVDA",
            "metric": "revenue",
            "start_date": "2024-01-29",
            "end_date": "2025-01-26",
        },
    ),

    (
        "Compare Apple and Microsoft FY2025 operating margin",
        ["AAPL", "MSFT"],
        "compare_companies",
        {
            "tickers": ["AAPL", "MSFT"],
            "metric": "operating_margin",
            "fiscal_year": 2025,
        },
    ),

    (
        "Calculate Alphabet FY2025 Q3 year-over-year revenue growth",
        ["GOOGL"],
        "calculate_quarterly_growth",
        {
            "ticker": "GOOGL",
            "metric": "revenue",
            "fiscal_year": 2025,
            "quarter": 3,
            "comparison": "yoy",
        },
    ),
]


def arguments_match(actual, expected):

    for key, value in expected.items():

        observed = actual.get(key)

        if isinstance(value, list):

            if not isinstance(observed, list):

                return False

            if sorted(observed) != sorted(value):

                return False

        elif observed != value:

            return False

    return True


def main():

    started = time.perf_counter()

    agent = DeterministicFinancialAgent()

    records = []

    statuses = Counter()

    latencies = []

    for question, tickers, expected_tool, expected_args in CASES:

        response = agent.research(

            AgentResearchRequest(

                question=question,

                tickers=tickers,

                as_of=CUTOFF,
            )
        )

        executed = [

            item

            for item in response.executions

            if item.executed
        ]

        correct_tool = any(

            item.tool_name == expected_tool

            for item in executed
        )

        correct_arguments = any(

            item.tool_name == expected_tool

            and arguments_match(
                item.arguments,
                expected_args,
            )

            for item in executed
        )

        cutoff_violations = sum(

            item.arguments.get("as_of") != CUTOFF

            for item in executed
        )

        future_source_violations = sum(

            source.get("filed_date", "") > CUTOFF

            for source in response.sources
        )

        scope_violations = 0

        for item in executed:

            companies = set(
                item.arguments.get("tickers", [])
            )

            if item.arguments.get("ticker"):

                companies.add(
                    item.arguments["ticker"]
                )

            if not companies.issubset(set(tickers)):

                scope_violations += 1

        statuses[response.status.value] += 1

        latencies.append(
            response.telemetry.total_latency_ms
        )

        record = {

            "question": question,

            "expected_tool": expected_tool,

            "expected_arguments": expected_args,

            "correct_tool": correct_tool,

            "correct_arguments": correct_arguments,

            "cutoff_violations": cutoff_violations,

            "future_source_violations": (
                future_source_violations
            ),

            "scope_violations": scope_violations,

            "response": response.model_dump(
                mode="json"
            ),
        }

        records.append(record)

        print(

            question,

            "| tool:", correct_tool,

            "| args:", correct_arguments,

            "| status:", response.status.value,

            "| latency:",
            round(
                response.telemetry.total_latency_ms,
                2,
            ),
        )

    total = len(records)

    report = {

        "total_requests": total,

        "correct_tool_selections": sum(
            item["correct_tool"]
            for item in records
        ),

        "correct_argument_requests": sum(
            item["correct_arguments"]
            for item in records
        ),

        "tool_selection_accuracy": sum(
            item["correct_tool"]
            for item in records
        ) / total,

        "argument_accuracy": sum(
            item["correct_arguments"]
            for item in records
        ) / total,

        "status_distribution": dict(statuses),

        "cutoff_violations": sum(
            item["cutoff_violations"]
            for item in records
        ),

        "future_source_violations": sum(
            item["future_source_violations"]
            for item in records
        ),

        "scope_violations": sum(
            item["scope_violations"]
            for item in records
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

    (root / "deterministic_agent_benchmark.json").write_text(
        json.dumps(report, indent=2)
    )

    (root / "deterministic_agent_benchmark_records.json").write_text(
        json.dumps(records, indent=2)
    )

    print("\nFINRESEARCH AI — FINANCIAL AGENT BENCHMARK")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":

    main()
