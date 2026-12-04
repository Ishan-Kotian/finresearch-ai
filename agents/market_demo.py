import argparse

from datetime import date
from pathlib import Path

from agents.market_schemas import (
    MarketResearchRequest,
)

from agents.nodes.market_analyst import (
    MarketIntelligenceAgent,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("question")

    parser.add_argument(
        "--tickers",
        nargs="+",
        default=[],
    )

    parser.add_argument(
        "--as-of",
        required=True,
    )

    args = parser.parse_args()

    request = MarketResearchRequest(
        question=args.question,
        tickers=args.tickers,
        as_of=date.fromisoformat(args.as_of),
    )

    agent = MarketIntelligenceAgent()

    response = agent.research(request)

    print("\nFINRESEARCH AI")
    print("MARKET INTELLIGENCE AGENT")

    print("\nSTATUS:", response.status.value)

    print("\n" + response.answer)

    print("\nTELEMETRY")

    print(
        response.telemetry.model_dump_json(
            indent=2
        )
    )

    output = Path("data/agents")

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = output / "latest_market_research.json"

    path.write_text(
        response.model_dump_json(indent=2)
    )

    print("\nSaved:", path)


if __name__ == "__main__":
    main()
