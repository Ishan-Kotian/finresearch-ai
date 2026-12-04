import json

from pathlib import Path


ROOT = Path("data/agents")


def main():

    baseline = json.loads(

        (
            ROOT
            / "baseline"
            / "financial_agent_benchmark.json"
        ).read_text()
    )

    optimized = json.loads(

        (
            ROOT
            / "financial_agent_benchmark.json"
        ).read_text()
    )

    metrics = [

        "tool_selection_accuracy",

        "argument_accuracy",

        "mean_latency_ms",

        "p95_latency_ms",

        "cutoff_violations",

        "scope_violations",

        "future_source_violations",
    ]

    report = {}

    for metric in metrics:

        before = baseline[metric]

        after = optimized[metric]

        report[metric] = {

            "baseline": before,

            "optimized": after,

            "absolute_change": after - before,
        }

    print(
        "\nFINRESEARCH AI — OPTIMIZATION COMPARISON"
    )

    print(
        json.dumps(report, indent=2)
    )

    (
        ROOT / "financial_agent_optimization.json"
    ).write_text(
        json.dumps(report, indent=2)
    )


if __name__ == "__main__":

    main()
