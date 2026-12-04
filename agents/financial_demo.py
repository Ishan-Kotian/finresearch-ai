import json
import argparse

from pathlib import Path

from agents.schemas import AgentResearchRequest

from agents.nodes.financial_analyst import (
    FinancialAnalystAgent,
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

    args = parser.parse_args()

    request = AgentResearchRequest(

        question=args.question,

        tickers=args.tickers,

        as_of=args.as_of,
    )

    agent = FinancialAnalystAgent()

    response = agent.research(request)

    print("\nFINRESEARCH AI — FINANCIAL ANALYST")

    print("Question:", response.question)

    print("Companies:", response.tickers)

    print("Status:", response.status.value)

    print("\nTOOL EXECUTIONS")

    for execution in response.executions:

        print(json.dumps({

            "tool": execution.tool_name,

            "arguments": execution.arguments,

            "status": execution.status,

            "executed": execution.executed,

            "latency_ms": execution.latency_ms,

            "warnings": execution.warnings,

        }, indent=2))

    print("\nFINANCIAL EVIDENCE")

    print(response.answer)

    print("\nTELEMETRY")

    print(
        response.telemetry.model_dump_json(
            indent=2
        )
    )

    print("\nWARNINGS")

    print(response.warnings)

    root = Path("data/agents")

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = root / "latest_financial_research.json"

    output.write_text(
        response.model_dump_json(indent=2)
    )

    print("\nREPORT SAVED:", output)


if __name__ == "__main__":

    main()
