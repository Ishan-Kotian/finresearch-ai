import json

import pandas as pd

from evaluation.batch_judge import (
    OUTPUT_DIR,
    load_candidate_pool,
    select_records,
    load_completed,
    validate_completed,
    calculate_hash,
    write_json,
)

from evaluation.llm_judge import validate_judgment

from llm.schemas import RelevanceJudgment


def main():

    pilot_dir = OUTPUT_DIR / "pilot"

    baseline_path = (
        pilot_dir / "judgments.jsonl"
    )

    grounding_path = (
        pilot_dir / "grounding_experiment.json"
    )

    manifest = json.loads(
        (pilot_dir / "manifest.json").read_text()
    )

    grounding = json.loads(
        grounding_path.read_text()
    )

    for field in [
        "model_digest",
        "prompt_version",
        "pool_sha256",
    ]:

        if grounding[field] != manifest[field]:

            raise ValueError(
                f"Provenance mismatch: {field}"
            )

    recovery_path = (
        pilot_dir / "recovery_experiment.jsonl"
    )

    if calculate_hash(recovery_path) != (
        grounding["recovery_log_sha256"]
    ):

        raise ValueError(
            "Recovery log checksum mismatch"
        )

    pool = load_candidate_pool()

    pilot = select_records(
        pool,
        "pilot",
    )

    records = pilot.to_dict(
        orient="records"
    )

    baseline = load_completed(
        baseline_path
    )

    validate_completed(
        baseline,
        records,
        manifest,
    )

    combined = {}

    for key, row in baseline.items():

        combined[key] = {
            "query_id": key[0],
            "chunk_id": key[1],
            "ai_relevance": row["relevance"],
            "ai_explanation": row["explanation"],
            "ai_evidence_quote": row["evidence_quote"],
            "annotation_method": "baseline",
            "grounding_method": None,
        }

    for row in grounding["results"]:

        if row["status"] != "validated":
            continue

        key = (
            row["query_id"],
            row["chunk_id"],
        )

        if key in combined:

            raise ValueError(
                f"Duplicate judgment: {key}"
            )

        judgment = row["judgment"]

        combined[key] = {
            "query_id": key[0],
            "chunk_id": key[1],
            "ai_relevance": judgment["relevance"],
            "ai_explanation": judgment["explanation"],
            "ai_evidence_quote": judgment["evidence_quote"],
            "annotation_method": "grounded",
            "grounding_method": row["grounding"]["method"],
        }

    expected_keys = {
        (row["query_id"], row["chunk_id"])
        for row in records
    }

    if set(combined) != expected_keys:

        raise ValueError(
            "Combined pilot does not match selected records"
        )

    for row in records:

        key = (
            row["query_id"],
            row["chunk_id"],
        )

        label = combined[key]

        judgment = RelevanceJudgment(
            relevance=label["ai_relevance"],
            explanation=label["ai_explanation"],
            evidence_quote=label["ai_evidence_quote"],
        )

        validate_judgment(
            judgment,
            row["text"],
        )

    ai_labels = pd.DataFrame(
        combined.values()
    )

    blind_columns = [
        "query_id",
        "chunk_id",
        "ticker",
        "query",
        "form",
        "filing_date",
        "section_name",
        "text",
        "source_url",
    ]

    blind = pilot[blind_columns].copy()

    blind = blind.sample(
        frac=1,
        random_state=42,
    ).reset_index(drop=True)

    blind.insert(
        0,
        "annotation_id",
        [
            f"PILOT-{i:03d}"
            for i in range(1, len(blind) + 1)
        ],
    )

    blind["human_relevance"] = pd.Series(
        [pd.NA] * len(blind),
        dtype="Int64",
    )

    blind["human_notes"] = ""

    ai_path = (
        pilot_dir / "combined_ai_labels.parquet"
    )

    human_path = (
        pilot_dir / "blind_human_labels.csv"
    )

    if human_path.exists():

        raise FileExistsError(
            "Human annotation file already exists. "
            "Refusing to overwrite human labels."
        )

    ai_labels.to_parquet(
        ai_path,
        index=False,
    )

    blind.to_csv(
        human_path,
        index=False,
    )

    report = {
        "total_records": len(blind),
        "baseline_records": len(baseline),
        "grounded_records": (
            len(combined) - len(baseline)
        ),
        "human_annotations_completed": 0,
        "model_digest": manifest["model_digest"],
        "prompt_version": manifest["prompt_version"],
        "pool_sha256": manifest["pool_sha256"],
        "baseline_sha256": calculate_hash(baseline_path),
        "grounding_sha256": calculate_hash(grounding_path),
        "ai_labels_sha256": calculate_hash(ai_path),
        "human_labels_initial_sha256": calculate_hash(
            human_path
        ),
    }

    write_json(
        pilot_dir / "consolidated_manifest.json",
        report,
    )

    print("=" * 60)
    print("FINRESEARCH AI — CONSOLIDATED PILOT")
    print("=" * 60)

    print(json.dumps(report, indent=2))

    print("\nAI LABELS:", ai_path)
    print("HUMAN LABELS:", human_path)


if __name__ == "__main__":

    main()
