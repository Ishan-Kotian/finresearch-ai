import argparse
import json
import time

from collections import Counter
from pathlib import Path

import numpy as np

from agents.risk_schemas import (
    RiskAgentRequest,
)

from agents.nodes.risk_analyst import (
    RiskIntelligenceAgent,
)

from risk.settings import (
    BASE_DIR,
    RISK_OUTPUT_DIR,
)


CASES = {
    "financial": "unified_risk",
    "market": "unified_risk",
    "financial_stress": "financial_stress",
    "portfolio_stress": "portfolio_stress",
    "historical_replay": "historical_replay",
    "qualitative": "unified_risk",
    "comprehensive": "unified_risk",
}


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--include-qualitative",
        action="store_true",
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    if not 1 <= args.repeats <= 10:

        raise ValueError(
            "Repeats must be between 1 and 10"
        )

    agent = RiskIntelligenceAgent()

    records = []

    started = time.perf_counter()

    for name, expected_engine in CASES.items():

        qualitative = name in {
            "qualitative",
            "comprehensive",
        }

        if (
            qualitative
            and not args.include_qualitative
        ):
            continue

        request_path = (
            BASE_DIR
            / "examples"
            / "risk"
            / f"{name}.json"
        )

        request = RiskAgentRequest.model_validate_json(
            request_path.read_text()
        )

        repeats = (
            1 if qualitative else args.repeats
        )

        for iteration in range(repeats):

            result = agent.research(request)

            telemetry = result.telemetry

            record = {
                "case": name,
                "iteration": iteration + 1,
                "qualitative": qualitative,
                "status": result.status.value,
                "expected_engine": expected_engine,
                "selected_engine": result.selected_engine,
                "correct_route": (
                    result.selected_engine
                    == expected_engine
                ),
                "engine_calls": telemetry.engine_calls,
                "routing_model_calls": (
                    telemetry.routing_model_calls
                ),
                "validation_performed": (
                    telemetry.validation_performed
                ),
                "latency_ms": telemetry.total_latency_ms,
                "payload_bytes": telemetry.payload_bytes,
                "response": result.model_dump(
                    mode="json"
                ),
            }

            records.append(record)

            print(
                f"{name:22s} | "
                f"{result.status.value:12s} | "
                f"{telemetry.total_latency_ms:.2f} ms",
                flush=True,
            )

    accepted = [
        item for item in records
        if item["status"] in {
            "success",
            "partial",
        }
    ]

    deterministic = [
        item["latency_ms"]
        for item in records
        if not item["qualitative"]
    ]

    qualitative = [
        item["latency_ms"]
        for item in records
        if item["qualitative"]
    ]

    report = {
        "total_requests": len(records),
        "accepted_requests": len(accepted),
        "status_distribution": dict(
            Counter(
                item["status"]
                for item in records
            )
        ),
        "routing_accuracy": (
            sum(
                item["correct_route"]
                for item in records
            ) / len(records)
        ),
        "routing_model_calls": sum(
            item["routing_model_calls"]
            for item in records
        ),
        "engine_budget_violations": sum(
            item["engine_calls"] > 1
            for item in records
        ),
        "unvalidated_accepted_results": sum(
            not item["validation_performed"]
            for item in accepted
        ),
        "deterministic_mean_latency_ms": float(
            np.mean(deterministic)
        ),
        "deterministic_p95_latency_ms": float(
            np.percentile(
                deterministic,
                95,
            )
        ),
        "qualitative_mean_latency_ms": (
            float(np.mean(qualitative))
            if qualitative else None
        ),
        "maximum_payload_bytes": max(
            item["payload_bytes"]
            for item in records
        ),
        "elapsed_seconds": round(
            time.perf_counter() - started,
            4,
        ),
    }

    RISK_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    suffix = (
        "full"
        if args.include_qualitative
        else "deterministic"
    )

    for filename, payload in [
        (
            f"risk_agent_{suffix}_benchmark.json",
            report,
        ),
        (
            f"risk_agent_{suffix}_records.json",
            records,
        ),
    ]:

        (
            RISK_OUTPUT_DIR / filename
        ).write_text(
            json.dumps(
                payload,
                indent=2,
                allow_nan=False,
            )
        )

    print("\nRISK AGENT BENCHMARK")

    print(json.dumps(report, indent=2))

    if (
        report["routing_accuracy"] != 1
        or report["routing_model_calls"] != 0
        or report["engine_budget_violations"] != 0
        or report["unvalidated_accepted_results"] != 0
        or any(
            item["status"] in {
                "blocked",
                "failed",
            }
            for item in records
        )
        or not accepted
    ):

        raise SystemExit(
            "Risk agent benchmark failed"
        )


if __name__ == "__main__":

    main()
