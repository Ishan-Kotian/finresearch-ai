import argparse

from datetime import date

import pandas as pd

from competitor.schemas import (
    FinancialPeerRequest,
)

from competitor.financial_engine import (
    FinancialPeerEngine,
)

from competitor.metric_registry import (
    COMPETITOR_METRICS,
)

from competitor.settings import (
    COMPETITOR_OUTPUT_DIR,
)


def format_value(value, unit):

    if value is None:
        return "N/A"

    if unit == "ratio":
        return f"{value:.2%}"

    if abs(value) >= 1_000_000_000:
        return f"${value / 1_000_000_000:,.2f}B"

    return f"${value / 1_000_000:,.2f}M"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tickers",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--fiscal-year",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        required=True,
    )

    parser.add_argument(
        "--metrics",
        nargs="+",
        default=list(COMPETITOR_METRICS),
    )

    args = parser.parse_args()

    request = FinancialPeerRequest(
        tickers=args.tickers,
        fiscal_year=args.fiscal_year,
        as_of=args.as_of,
        metrics=args.metrics,
    )

    result = FinancialPeerEngine().analyze(
        request
    )

    print("\nFINANCIAL PEER BENCHMARKING")

    print("Status:", result.status.value)

    print("Fiscal year:", request.fiscal_year)

    print("Information cutoff:", request.as_of)

    print("Coverage:", f"{result.coverage_ratio:.2%}")

    rows = []

    for metric in request.metrics:

        row = {"metric": metric}

        for ticker in request.tickers:

            item = next(
                (
                    value
                    for value in result.values
                    if value.metric == metric
                    and value.ticker == ticker
                ),
                None,
            )

            row[ticker] = (
                format_value(item.value, item.unit)
                if item else "N/A"
            )

        rows.append(row)

    print("\nFINANCIAL METRICS")

    print(
        pd.DataFrame(rows).to_string(index=False)
    )

    print("\nPEER RANKINGS")

    for summary in result.summaries:

        if summary.comparable:

            print(
                summary.metric,
                "| Median:",
                format_value(
                    summary.cohort_median,
                    summary.unit,
                ),
                "| Ranks:",
                summary.ranks,
            )

        else:

            print(
                summary.metric,
                "| Ranking withheld:",
                summary.reason,
            )

    print("\nFISCAL PERIODS")

    for ticker in request.tickers:

        item = next(
            (
                value
                for value in result.values
                if value.ticker == ticker
            ),
            None,
        )

        if item:

            print(
                ticker,
                item.period_start,
                "to",
                item.period_end,
            )

    print("\nEvidence records:", len(result.evidence))

    print(
        "Latency:",
        round(result.latency_ms, 3),
        "ms",
    )

    COMPETITOR_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        COMPETITOR_OUTPUT_DIR
        / "latest_financial_comparison.json"
    )

    output.write_text(
        result.model_dump_json(indent=2)
    )

    print("\nSaved:", output)

    if result.status.value in {"failed", "blocked"}:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
