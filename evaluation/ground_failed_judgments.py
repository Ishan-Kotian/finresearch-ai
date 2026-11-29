import json
import time

from datetime import datetime, timezone

from evaluation.batch_judge import (
    OUTPUT_DIR,
    load_candidate_pool,
    select_records,
    calculate_hash,
    write_json,
)

from evaluation.evidence_grounding import (
    ground_evidence_quote,
    EvidenceGroundingError,
    GROUNDING_VERSION,
)

from evaluation.llm_judge import (
    validate_judgment,
)

from llm.schemas import RelevanceJudgment


def main():

    pilot_dir = OUTPUT_DIR / "pilot"

    recovery_path = (
        pilot_dir / "recovery_experiment.jsonl"
    )

    output_path = (
        pilot_dir / "grounding_experiment.json"
    )

    manifest = json.loads(
        (pilot_dir / "manifest.json").read_text()
    )

    pool = load_candidate_pool()

    pilot = select_records(pool, "pilot")

    lookup = {
        (row["query_id"], row["chunk_id"]): row
        for row in pilot.to_dict(
            orient="records"
        )
    }

    completed = {
        (row["query_id"], row["chunk_id"])
        for row in (
            json.loads(line)
            for line in (
                pilot_dir / "judgments.jsonl"
            ).read_text().splitlines()
            if line.strip()
        )
    }

    experiments = {}

    for line in recovery_path.read_text().splitlines():

        if not line.strip():
            continue

        row = json.loads(line)

        key = (
            row["query_id"],
            row["chunk_id"],
        )

        if row["status"] == "failed":

            experiments[key] = row

    results = []

    print("=" * 60)
    print("FINRESEARCH AI — EVIDENCE GROUNDING")
    print("=" * 60)

    for key, experiment in experiments.items():

        if key in completed:
            continue

        if key not in lookup:

            raise ValueError(
                f"Unexpected pilot record: {key}"
            )

        if (
            experiment["model_digest"]
            != manifest["model_digest"]
        ):

            raise ValueError(
                "Model digest mismatch"
            )

        if (
            experiment["prompt_version"]
            != manifest["prompt_version"]
        ):

            raise ValueError(
                "Prompt version mismatch"
            )

        record = lookup[key]

        # Use the initial rejected judgment,
        # not a potentially modified retry.

        rejected = experiment[
            "diagnostics"
        ][0]["rejected_judgment"]

        judgment = (
            RelevanceJudgment.model_validate(
                rejected
            )
        )

        start = time.perf_counter()

        print("\nQUERY:", key[0])
        print("GRADE:", judgment.relevance)

        try:

            grounding = ground_evidence_quote(
                quote=judgment.evidence_quote,
                passage=record["text"],
            )

            corrected = (
                RelevanceJudgment.model_validate({
                    **judgment.model_dump(),
                    "evidence_quote": (
                        grounding.grounded_quote
                    ),
                })
            )

            validate_judgment(
                corrected,
                record["text"],
            )

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            result = {
                "query_id": key[0],
                "chunk_id": key[1],
                "ticker": record["ticker"],
                "split": record["split"],
                "status": "validated",
                "judgment": corrected.model_dump(),
                "grounding": grounding.model_dump(),
                "grounding_latency_ms": elapsed_ms,
                "source_url": record["source_url"],
            }

            print("METHOD:", grounding.method)

            print(
                "ORIGINAL QUOTE:",
                repr(grounding.original_quote),
            )

            print(
                "GROUNDED QUOTE:",
                repr(grounding.grounded_quote),
            )

            print(
                "SOURCE OFFSETS:",
                grounding.start_offset,
                grounding.end_offset,
            )

            print(
                "LATENCY:",
                round(elapsed_ms, 3),
                "ms",
            )

            print("VALIDATION: PASSED")

        except (
            EvidenceGroundingError,
            ValueError,
        ) as error:

            result = {
                "query_id": key[0],
                "chunk_id": key[1],
                "status": "failed",
                "error": str(error),
            }

            print("VALIDATION: FAILED")
            print("ERROR:", error)

        results.append(result)

    validated = sum(
        row["status"] == "validated"
        for row in results
    )

    report = {
        "grounding_version": GROUNDING_VERSION,
        "model_digest": manifest["model_digest"],
        "prompt_version": manifest["prompt_version"],
        "pool_sha256": manifest["pool_sha256"],
        "recovery_log_sha256": calculate_hash(
            recovery_path
        ),
        "baseline_completed": len(completed),
        "experiment_records": len(results),
        "validated": validated,
        "unresolved": len(results) - validated,
        "combined_validated": (
            len(completed) + validated
        ),
        "total_pilot_records": len(pilot),
        "additional_llm_calls": 0,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "results": results,
    }

    write_json(output_path, report)

    print("\nGROUNDING EXPERIMENT SUMMARY")
    print("=" * 60)

    print("Baseline validated:", len(completed))
    print("Recovered:", validated)
    print("Unresolved:", len(results) - validated)

    print(
        "Combined validated:",
        report["combined_validated"],
        "/",
        len(pilot),
    )

    print("Additional LLM calls: 0")
    print("Output:", output_path)


if __name__ == "__main__":

    main()
