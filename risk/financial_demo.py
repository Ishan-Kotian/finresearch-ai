import argparse

from datetime import date

from risk.schemas import RiskResearchRequest

from risk.financial_engine import FinancialRiskEngine

from risk.financial_specs import FINANCIAL_CATEGORIES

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
        required=True,
    )

    parser.add_argument(
        "--as-of",
        required=True,
    )

    args = parser.parse_args()

    as_of = date.fromisoformat(args.as_of)

    request = RiskResearchRequest(
        question="Assess fundamental financial risk",
        tickers=args.tickers,
        as_of=as_of,
        start_date=date(args.fiscal_year, 1, 1),
        end_date=min(
            date(args.fiscal_year, 12, 31),
            as_of,
        ),
        fiscal_year=args.fiscal_year,
        categories=sorted(
            FINANCIAL_CATEGORIES,
            key=lambda category: category.value,
        ),
        include_qualitative=False,
    )

    engine = FinancialRiskEngine()

    result = engine.analyze(request)

    print("\nFINRESEARCH AI")
    print("FINANCIAL RISK INTELLIGENCE")

    print("\nStatus:", result.status.value)

    for ticker in request.tickers:

        print(f"\n{'=' * 75}")
        print(ticker)
        print("=" * 75)

        for item in result.indicators:

            if item.ticker != ticker:
                continue

            if item.value is None:

                value = "Unavailable"

            elif item.name in {
                "current_ratio",
                "cash_ratio",
            }:

                value = f"{item.value:.2f}x"

            else:

                value = f"{item.value:.2%}"

            print(
                f"{item.name:30s} | "
                f"{value:14s} | "
                f"{item.severity.value}"
            )

    print("\nCOVERAGE")

    print(
        result.coverage.model_dump_json(
            indent=2
        )
    )

    print("\nEvidence records:", len(result.evidence))

    print("Latency:", round(result.latency_ms, 2), "ms")

    print("\nWARNINGS")

    for warning in result.warnings:

        print("-", warning)

    RISK_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        RISK_OUTPUT_DIR
        / "latest_financial_risk.json"
    )

    output.write_text(
        result.model_dump_json(indent=2)
    )

    print("\nSaved:", output)


if __name__ == "__main__":

    main()
