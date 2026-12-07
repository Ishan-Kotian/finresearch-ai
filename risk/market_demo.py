import argparse

from datetime import date

from risk.schemas import RiskResearchRequest

from risk.market_engine import MarketRiskEngine

from risk.settings import RISK_OUTPUT_DIR


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tickers",
        nargs="+",
        required=True,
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

    args = parser.parse_args()

    request = RiskResearchRequest(
        question="Assess historical market risk",
        tickers=args.tickers,
        start_date=date.fromisoformat(
            args.start_date
        ),
        end_date=date.fromisoformat(
            args.end_date
        ),
        as_of=date.fromisoformat(
            args.as_of
        ),
        categories=["market", "tail_risk"],
        include_qualitative=False,
    )

    result = MarketRiskEngine().analyze(
        request
    )

    print("\nFINRESEARCH AI")
    print("QUANTITATIVE MARKET RISK")

    print("\nStatus:", result.status.value)

    for ticker in request.tickers:

        print(f"\n{'=' * 65}")
        print(ticker)
        print("=" * 65)

        for item in result.indicators:

            if item.ticker != ticker:

                continue

            value = (
                f"{item.value:.2%}"
                if item.value is not None
                else "Unavailable"
            )

            print(
                f"{item.name:25s} | "
                f"{value:14s} | "
                f"{item.severity.value}"
            )

    print("\nCoverage:")

    print(
        result.coverage.model_dump_json(
            indent=2
        )
    )

    print(
        "\nLatency:",
        round(result.latency_ms, 2),
        "ms",
    )

    for warning in result.warnings:

        print("WARNING:", warning)

    RISK_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        RISK_OUTPUT_DIR
        / "latest_market_risk.json"
    )

    path.write_text(
        result.model_dump_json(indent=2)
    )

    print("\nSaved:", path)


if __name__ == "__main__":

    main()
