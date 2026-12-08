import argparse

from datetime import date

from risk.schemas import RiskResearchRequest

from risk.qualitative_engine import (
    QualitativeRiskEngine,
)

from risk.qualitative_settings import (
    QUALITATIVE_CATEGORIES,
)

from risk.settings import RISK_OUTPUT_DIR


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tickers",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--categories",
        nargs="+",
        default=sorted(
            category.value
            for category in QUALITATIVE_CATEGORIES
        ),
    )

    parser.add_argument(
        "--start-date",
        required=True,
    )

    parser.add_argument(
        "--end-date",
        required=True,
    )

    parser.add_argument(
        "--as-of",
        required=True,
    )

    parser.add_argument(
        "--mode",
        choices=["fast", "deep"],
        default="fast",
    )

    parser.add_argument(
        "--max-tasks",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    request = RiskResearchRequest(
        question="Assess disclosed qualitative risks",
        tickers=args.tickers,
        start_date=date.fromisoformat(args.start_date),
        end_date=date.fromisoformat(args.end_date),
        as_of=date.fromisoformat(args.as_of),
        categories=args.categories,
        include_qualitative=True,
    )

    result = QualitativeRiskEngine().analyze(
        request,
        mode=args.mode,
        max_tasks=args.max_tasks,
    )

    print("\nFINRESEARCH AI")
    print("SEC QUALITATIVE RISK INTELLIGENCE")

    print("\nStatus:", result.status.value)

    evidence = {
        item.evidence_id: item
        for item in result.evidence
    }

    for finding in result.findings:

        print(
            f"\n{finding.ticker} | "
            f"{finding.category.value.upper()}"
        )

        print(finding.claim)

        print(
            "Severity:",
            finding.severity.value,
        )

        for key in finding.evidence_ids:

            source = evidence[key]

            print(
                f"  [{key}] "
                f"{source.source_name} | "
                f"{source.available_date}"
            )

            print(" ", source.source_url)

    print("\nDISCLOSURE COVERAGE")

    print(
        result.disclosure_coverage.model_dump_json(
            indent=2
        )
    )

    print("\nFindings:", len(result.findings))

    print("Evidence:", len(result.evidence))

    print("Executed tasks:", len(result.tasks))

    print(
        "Latency:",
        round(result.latency_ms / 1000, 2),
        "seconds",
    )

    for warning in result.warnings:

        print("WARNING:", warning)

    RISK_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        RISK_OUTPUT_DIR
        / "latest_qualitative_risk.json"
    )

    path.write_text(
        result.model_dump_json(indent=2)
    )

    print("\nSaved:", path)


if __name__ == "__main__":

    main()
