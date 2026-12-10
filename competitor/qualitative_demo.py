import argparse

from datetime import date

import pandas as pd

from competitor.qualitative_engine import (
    QualitativeCompetitorEngine,
)

from competitor.qualitative_schemas import (
    QualitativePeerRequest,
)

from competitor.qualitative_taxonomy import (
    CompetitiveDimension,
    DEFAULT_DIMENSIONS,
    SWOTCategory,
)

from competitor.settings import (
    COMPETITOR_OUTPUT_DIR,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tickers",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        required=True,
    )

    parser.add_argument(
        "--start-date",
        type=date.fromisoformat,
    )

    parser.add_argument(

        "--dimensions",

        nargs="+",

        choices=[
            item.value
            for item in CompetitiveDimension
        ],

        default=[
            item.value
            for item in DEFAULT_DIMENSIONS
        ],
    )

    parser.add_argument(
        "--mode",
        choices=["fast", "deep"],
        default="fast",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--max-tasks",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    request = QualitativePeerRequest(

        tickers=args.tickers,

        as_of=args.as_of,

        start_date=args.start_date,

        dimensions=args.dimensions,

        mode=args.mode,

        top_k=args.top_k,

        max_tasks=args.max_tasks,
    )

    result = QualitativeCompetitorEngine().analyze(
        request
    )

    print("\nSEC COMPETITIVE INTELLIGENCE")

    print("Status:", result.status.value)

    print("Requested tasks:", result.requested_tasks)

    print("Executed tasks:", result.executed_tasks)

    print("Covered tasks:", result.covered_tasks)

    print(
        "Evidence coverage:",
        f"{result.evidence_coverage:.2%}",
    )

    print("Findings:", len(result.findings))

    print("Evidence sources:", len(result.evidence))

    print(
        "Latency:",
        round(result.latency_ms / 1000, 2),
        "seconds",
    )

    evidence_map = {

        source.evidence_id: source

        for source in result.evidence
    }

    for ticker in request.tickers:

        print("\n" + "=" * 70)

        print("COMPANY:", ticker)

        for dimension in request.dimensions:

            print(
                "\n",
                dimension.value.upper(),
            )

            selected = [

                finding

                for finding in result.findings

                if finding.ticker == ticker

                and finding.dimension == dimension
            ]

            if not selected:

                print("No accepted findings.")

                continue

            for finding in selected:

                print("-", finding.claim)

                for evidence_id in finding.evidence_ids:

                    source = evidence_map[evidence_id]

                    print(
                        "  Source:",
                        source.form,
                        source.filing_date,
                        source.section_name,
                    )

                    print(
                        "  URL:",
                        source.source_url,
                    )

        print("\nPROVISIONAL SWOT")

        for category in SWOTCategory:

            print("\n", category.value.upper())

            selected = [

                finding

                for finding in result.findings

                if finding.ticker == ticker

                and finding.swot_category == category
            ]

            if not selected:

                print("Not established by accepted evidence.")

            for finding in selected:

                print("-", finding.claim)

    print("\nTASK STATUS")

    rows = [

        {
            "ticker": item.task.ticker,
            "dimension": item.task.dimension.value,
            "status": item.status.value,
            "findings": len(item.finding_ids),
            "latency_seconds": item.latency_ms / 1000,
        }

        for item in result.tasks
    ]

    print(
        pd.DataFrame(rows)
        .round(2)
        .to_string(index=False)
    )

    COMPETITOR_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (

        COMPETITOR_OUTPUT_DIR

        / "latest_qualitative_comparison.json"
    )

    output.write_text(
        result.model_dump_json(indent=2)
    )

    pd.DataFrame(rows).to_csv(

        COMPETITOR_OUTPUT_DIR

        / "latest_qualitative_tasks.csv",

        index=False,
    )

    print("\nSaved:", output)

    if result.status.value in {
        "failed",
        "blocked",
    }:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
