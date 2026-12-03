import json

from pathlib import Path
from collections import Counter


REPORT_PATH = Path(
    "data/evaluation/reports/"
    "rag_engine_benchmark.json"
)


def main():

    report = json.loads(
        REPORT_PATH.read_text()
    )

    records = report["records"]

    failures = [
        record for record in records
        if record["status"] in {
            "generation_failed",
            "validation_failed",
        }
    ]

    print("TOTAL REQUESTS:", len(records))

    print("FAILED REQUESTS:", len(failures))

    print(
        "STATUS DISTRIBUTION:",
        dict(Counter(
            r["status"] for r in records
        )),
    )

    for index, record in enumerate(
        failures, start=1
    ):

        print("\n" + "=" * 70)

        print("FAILURE:", index)

        print("QUESTION:", record["question"])

        print("MODE:", record["mode"])

        print("STATUS:", record["status"])

        print(
            "LATENCY:",
            round(record["total_latency_ms"], 2),
        )

        print(
            "INFERENCE:",
            round(record["inference_ms"], 2),
        )

        print(
            "ESTIMATED INPUT:",
            record["estimated_input_tokens"],
        )

        print(
            "REPORTED OUTPUT:",
            record["completion_tokens"],
        )

        print(
            "LLM CALLS:",
            record["llm_calls"],
        )

    print("\nFAILURE ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
