import argparse

from pathlib import Path

from agents.sec_schemas import (
    SECResearchRequest,
)

from agents.nodes.sec_research import (
    SECResearchAgent,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--question",
        required=True,
    )

    parser.add_argument(
        "--tickers",
        nargs="*",
        default=[],
    )

    parser.add_argument(
        "--as-of",
        required=True,
    )

    parser.add_argument(
        "--start-date",
        default=None,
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

    args = parser.parse_args()

    request = SECResearchRequest(

        question=args.question,

        tickers=args.tickers,

        as_of=args.as_of,

        start_date=args.start_date,

        mode=args.mode,

        top_k=args.top_k,
    )

    agent = SECResearchAgent()

    response = agent.research(request)

    print("\nFINRESEARCH AI — SEC RESEARCH AGENT")

    print("Question:", response.question)

    print("Companies:", response.tickers)

    print("Cutoff:", response.as_of)

    print("Status:", response.status.value)

    print("\nVERIFIED RESEARCH")

    print(response.answer)

    print("\nSEC SOURCES")

    for source in response.sources:

        print(

            source.evidence_id,

            source.ticker,

            source.form,

            source.filing_date,

            source.section_name,
        )

        print(source.source_url)

    print("\nWARNINGS")

    for warning in response.warnings:

        print("-", warning)

    print("\nTELEMETRY")

    print(
        response.telemetry.model_dump_json(
            indent=2
        )
    )

    root = Path("data/agents")

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = root / "latest_sec_research.json"

    output.write_text(
        response.model_dump_json(indent=2)
    )

    print("\nREPORT SAVED:", output)


if __name__ == "__main__":

    main()
