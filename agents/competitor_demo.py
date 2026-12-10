import argparse

from pathlib import Path

from agents.competitor_schemas import (
    CompetitorAgentRequest,
    CompetitorSecurityContext,
)

from agents.nodes.competitor_analyst import (
    CompetitorAnalystAgent,
)

from competitor.unified_schemas import (
    UnifiedCompetitorRequest,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--request", required=True)

    parser.add_argument(
        "--allowed-tickers",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--as-of",
        required=True,
    )

    args = parser.parse_args()

    research = UnifiedCompetitorRequest.model_validate_json(
        Path(args.request).read_text()
    )

    context = CompetitorSecurityContext(

        allowed_tickers=tuple(args.allowed_tickers),

        as_of=args.as_of,
    )

    request = CompetitorAgentRequest(

        research=research,

        context=context,
    )

    agent = CompetitorAnalystAgent()

    result = agent.research(request)

    print("\n" + "=" * 65)

    print("FINRESEARCH AI - COMPETITOR ANALYST")

    print("=" * 65)

    print(result.answer)

    print("\nEXECUTION TELEMETRY")

    print(
        result.telemetry.model_dump_json(
            indent=2
        )
    )

    print("\nWARNINGS")

    for warning in result.warnings:

        print("-", warning)

    output = Path(

        "data/agents/"

        "latest_competitor_agent_response.json"
    )

    output.parent.mkdir(

        parents=True,

        exist_ok=True,
    )

    output.write_text(
        result.model_dump_json(indent=2)
    )

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
