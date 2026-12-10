import argparse

from pathlib import Path

from agents.competitor_schemas import (
    CompetitorSecurityContext,
)

from agents.competitor_argument_resolver import (
    CompetitorArgumentResolver,
)

from agents.nodes.natural_language_competitor import (
    NaturalLanguageCompetitorAgent,
)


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
    )

    parser.add_argument(
        "--resolve-only",
        action="store_true",
    )

    args = parser.parse_args()

    context = CompetitorSecurityContext(
        allowed_tickers=tuple(args.tickers),
        as_of=args.as_of,
    )

    if args.resolve_only:

        resolver = CompetitorArgumentResolver()

        result = resolver.resolve(
            args.question,
            context,
        )

        print(
            result.model_dump_json(indent=2)
        )

        return

    agent = NaturalLanguageCompetitorAgent()

    result = agent.research(
        args.question,
        context,
    )

    print("\nFINRESEARCH AI")

    print("NATURAL LANGUAGE COMPETITOR ANALYST")

    print("-" * 60)

    print("Question:", result.question)

    print("Status:", result.status)

    print(
        "Resolver latency:",
        f"{result.resolver_latency_ms:.3f} ms",
    )

    print("-" * 60)

    for warning in result.resolution.warnings:

        print("Resolution note:", warning)

    if result.execution:

        print("\n" + result.execution.answer)

        print("\nTELEMETRY")

        print(
            result.execution.telemetry.model_dump_json(
                indent=2
            )
        )

    output = Path(
        "data/agents/"
        "latest_natural_competitor_response.json"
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
