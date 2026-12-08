import argparse
import json

from pathlib import Path

from agents.risk_schemas import (
    RiskAgentRequest,
)

from agents.nodes.risk_analyst import (
    RiskIntelligenceAgent,
)

from risk.settings import RISK_OUTPUT_DIR


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--request",
        required=True,
    )

    args = parser.parse_args()

    request = RiskAgentRequest.model_validate_json(
        Path(args.request).read_text()
    )

    agent = RiskIntelligenceAgent()

    result = agent.research(request)

    print(result.answer)

    print("\nSTATUS:", result.status.value)

    print("ENGINE:", result.selected_engine)

    print("\nTELEMETRY")

    print(
        result.telemetry.model_dump_json(
            indent=2
        )
    )

    for warning in result.warnings:

        print("WARNING:", warning)

    RISK_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        RISK_OUTPUT_DIR
        / "latest_risk_agent_response.json"
    )

    output.write_text(
        json.dumps(
            result.model_dump(mode="json"),
            indent=2,
            allow_nan=False,
        )
    )

    print("\nSaved:", output)


if __name__ == "__main__":

    main()
