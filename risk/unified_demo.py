import argparse

from datetime import date

from risk.schemas import RiskResearchRequest

from risk.taxonomy import RiskCategory

from risk.unified_engine import UnifiedRiskEngine

from risk.settings import RISK_OUTPUT_DIR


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
        default=None,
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
        "--categories",
        nargs="+",
        default=[
            item.value
            for item in RiskCategory
        ],
    )

    parser.add_argument(
        "--no-qualitative",
        action="store_true",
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
        question="Build unified company risk profile",
        tickers=args.tickers,
        fiscal_year=args.fiscal_year,
        start_date=date.fromisoformat(
            args.start_date
        ),
        end_date=date.fromisoformat(
            args.end_date
        ),
        as_of=date.fromisoformat(
            args.as_of
        ),
        categories=args.categories,
        include_qualitative=not args.no_qualitative,
    )

    result = UnifiedRiskEngine().analyze(
        request,
        mode=args.mode,
        max_qualitative_tasks=args.max_tasks,
    )

    print("\nFINRESEARCH AI")
    print("UNIFIED RISK INTELLIGENCE")

    print("\nStatus:", result.status.value)

    print("\nDOMAIN EXECUTIONS")

    for item in result.executions:

        print(
            f"{item.domain:15s} | "
            f"{item.status.value:12s} | "
            f"{item.latency_ms:.2f} ms"
        )

    for profile in result.companies:

        print("\n" + "=" * 70)

        print(profile.ticker)

        print("=" * 70)

        print("\nQUANTITATIVE INDICATORS")

        for item in result.indicators:

            if item.ticker != profile.ticker:
                continue

            value = (
                f"{item.value:.4f}"
                if item.value is not None
                else "Unavailable"
            )

            print(
                f"{item.name:30s} | "
                f"{value:15s} | "
                f"{item.severity.value}"
            )

        print("\nQUALITATIVE DISCLOSURES")

        for item in result.findings:

            if item.ticker != profile.ticker:
                continue

            print(
                f"\n[{item.category.value}] "
                f"{item.claim}"
            )

            print(
                "Evidence:",
                ", ".join(item.evidence_ids),
            )

        print(
            "\nQuantitative coverage:",
            f"{profile.quantitative_coverage.coverage_ratio:.1%}",
        )

        print(
            "Qualitative coverage:",
            (
                f"{profile.qualitative_coverage.coverage_ratio:.1%}"
                if profile.qualitative_coverage.requested
                else "Not requested"
            ),
        )

    print("\nTOTAL EVIDENCE:", len(result.evidence))

    print(
        "TOTAL LATENCY:",
        round(result.latency_ms / 1000, 3),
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
        / "latest_unified_risk.json"
    )

    path.write_text(
        result.model_dump_json(indent=2)
    )

    print("\nSaved:", path)


if __name__ == "__main__":

    main()
