import json
import time

from pathlib import Path
from collections import Counter

import numpy as np

from financial.tools.registry import (
    FinancialToolRegistry,
)


ROOT = Path("data/financial")

CUTOFF = "2026-11-04"

TICKERS = [
    "AAPL",
    "AMD",
    "GOOGL",
    "MSFT",
    "NVDA",
]


def build_requests():

    requests = []

    for ticker in TICKERS:

        company = {

            "ticker": ticker,

            "fiscal_year": 2025,

            "as_of": CUTOFF,
        }

        metric = {

            **company,

            "metric": "revenue",
        }

        requests.extend([

            (
                "get_financial_statement",
                company,
            ),

            (
                "reconcile_financials",
                metric,
            ),

            (
                "get_quarterly_financials",
                metric,
            ),

            (
                "calculate_annual_growth",
                metric,
            ),

            (
                "calculate_quarterly_growth",
                {
                    **metric,
                    "quarter": 3,
                    "comparison": "yoy",
                },
            ),

            (
                "calculate_quarterly_growth",
                {
                    **metric,
                    "quarter": 3,
                    "comparison": "qoq",
                },
            ),

            (
                "calculate_ttm",
                {
                    **metric,
                    "quarter": 4,
                },
            ),
        ])

    for metric in [

        "revenue",

        "net_income",

        "operating_margin",

        "gross_margin",

        "free_cash_flow",
    ]:

        requests.append((

            "compare_companies",

            {

                "tickers": TICKERS,

                "metric": metric,

                "fiscal_year": 2025,

                "as_of": CUTOFF,
            }
        ))

    requests.append((

        "get_financial_metric",

        {

            "ticker": "NVDA",

            "metric": "revenue",

            "start_date": "2024-01-29",

            "end_date": "2025-01-26",

            "as_of": CUTOFF,
        }
    ))

    return requests


def main():

    started = time.perf_counter()

    registry = FinancialToolRegistry()

    requests = build_requests()

    records = []

    statuses = Counter()

    latencies = []

    for name, arguments in requests:

        result = registry.execute(

            name,

            arguments,
        )

        statuses[result.status.value] += 1

        latencies.append(result.latency_ms)

        records.append({

            "arguments": arguments,

            **result.model_dump(mode="json"),
        })

        print(

            name,

            arguments.get("ticker", "MULTI"),

            result.status.value,

            f"{result.latency_ms:.2f} ms",
        )

    report = {

        "registered_tools": len(
            registry.list_tools()
        ),

        "total_requests": len(requests),

        "status_distribution": dict(statuses),

        "successful_requests": statuses["success"],

        "partial_requests": statuses["partial"],

        "blocked_requests": statuses["blocked"],

        "error_requests": statuses["error"],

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

    ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    (ROOT / "financial_tool_benchmark.json").write_text(

        json.dumps(report, indent=2)
    )

    (ROOT / "financial_tool_responses.json").write_text(

        json.dumps(records, indent=2)
    )

    (ROOT / "financial_tool_registry.json").write_text(

        json.dumps(
            registry.list_tools(),
            indent=2,
        )
    )

    print("\nFINRESEARCH AI — FINANCIAL TOOL BENCHMARK")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":

    main()
