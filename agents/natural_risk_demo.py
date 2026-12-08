import argparse

from datetime import date
from pathlib import Path

from agents.risk_context import (
    RiskResearchContext,
    PortfolioInputs,
)

from agents.nodes.natural_language_risk import (
    NaturalLanguageRiskAgent,
)

from risk.settings import RISK_OUTPUT_DIR


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("question")

    parser.add_argument(
        "--tickers",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--as-of",
        required=True,
        type=date.fromisoformat,
    )

    parser.add_argument(
        "--portfolio",
        default=None,
    )

    args = parser.parse_args()

    context = RiskResearchContext(
        as_of=args.as_of,
        tickers=args.tickers,
    )

    portfolio = None

    if args.portfolio:

        portfolio = PortfolioInputs.model_validate_json(
            Path(args.portfolio).read_text()
        )

    agent = NaturalLanguageRiskAgent()

    result = agent.research(
        args.question,
        context,
        portfolio,
    )

    print("STATUS:", result.status)

    print("\nARGUMENT RESOLUTION")

    print(
        result.resolution.model_dump_json(
            indent=2
        )
    )

    if result.execution:

        print("\n", result.execution.answer)

    print(
        "\nResolver latency:",
        round(result.resolver_latency_ms, 3),
        "ms",
    )

    print(
        "Total latency:",
        round(result.total_latency_ms, 3),
        "ms",
    )

    RISK_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        RISK_OUTPUT_DIR
        / "latest_natural_risk_response.json"
    )

    output.write_text(
        result.model_dump_json(indent=2)
    )

    print("\nSaved:", output)


if __name__ == "__main__":

    main()
