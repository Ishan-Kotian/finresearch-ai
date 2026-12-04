import json

from collections import Counter
from pathlib import Path


ROOT = Path(
    "data/agents/experiments/dynamic_routing"
)


def main():

    records = json.loads(

        (
            ROOT
            / "financial_agent_benchmark_records.json"
        ).read_text()
    )

    rejection_reasons = Counter()

    tool_statuses = Counter()

    diagnostics = []

    for record in records:

        response = record["response"]

        if record["correct_arguments"]:
            continue

        print("\n" + "=" * 80)

        print("QUESTION:", record["question"])

        print("EXPECTED TOOL:", record["expected_tool"])

        print("\nEXPECTED ARGUMENTS:")

        print(json.dumps(
            record["expected_arguments"],
            indent=2,
        ))

        print("\nACTUAL EXECUTIONS:")

        for execution in response["executions"]:

            tool_statuses[
                execution["status"]
            ] += 1

            for warning in execution["warnings"]:

                rejection_reasons[warning] += 1

            print(json.dumps({

                "tool": execution["tool_name"],

                "arguments": execution["arguments"],

                "status": execution["status"],

                "executed": execution["executed"],

                "warnings": execution["warnings"],

            }, indent=2))

        print("\nAGENT WARNINGS:")

        print(response["warnings"])

        print("\nTELEMETRY:")

        print(json.dumps(
            response["telemetry"],
            indent=2,
        ))

        diagnostics.append(record)

    report = {

        "incorrect_requests": len(diagnostics),

        "tool_status_distribution": dict(
            tool_statuses
        ),

        "rejection_reasons": dict(
            rejection_reasons
        ),
    }

    print("\n" + "=" * 80)

    print("ROUTING DIAGNOSTICS SUMMARY")

    print(json.dumps(report, indent=2))

    (
        ROOT / "routing_diagnostics.json"
    ).write_text(
        json.dumps(report, indent=2)
    )


if __name__ == "__main__":

    main()
