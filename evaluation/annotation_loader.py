import json

from pathlib import Path

import pandas as pd

from evaluation.verification_schemas import HumanLabel


ROOT = Path(
    "data/evaluation/verification_annotations"
)

DATASET_PATH = ROOT / "verification_dataset.jsonl"

ANNOTATION_PATH = ROOT / "human_annotations.csv"


IMMUTABLE_FIELDS = [
    "example_id",
    "group_id",
    "question",
    "claim",
    "evidence_id",
    "evidence_text",
    "ticker",
    "source_url",
    "split",
]


def load_annotations(
    dataset_path=DATASET_PATH,
    annotation_path=ANNOTATION_PATH,
    split="development",
):

    if split not in {"development", "test"}:
        raise ValueError("Invalid evaluation split")

    original_rows = [
        json.loads(line)
        for line in Path(dataset_path)
        .read_text()
        .splitlines()
        if line.strip()
    ]

    original = {
        row["example_id"]: row
        for row in original_rows
    }

    if len(original) != len(original_rows):
        raise ValueError("Duplicate dataset IDs")

    annotations = pd.read_csv(
        annotation_path,
        dtype=str,
        keep_default_na=False,
    )

    if annotations["example_id"].duplicated().any():
        raise ValueError("Duplicate annotation IDs")

    if set(annotations["example_id"]) != set(original):
        raise ValueError("Annotation dataset IDs changed")

    selected = []

    for row in annotations.to_dict("records"):

        reference = original[row["example_id"]]

        for field in IMMUTABLE_FIELDS:

            if row[field] != reference[field]:

                raise ValueError(
                    f"Modified field: {field} "
                    f"for {row['example_id']}"
                )

        if row["split"] != split:
            continue

        label = row["human_label"].strip()

        if not label:

            raise ValueError(
                f"Missing human label: "
                f"{row['example_id']}"
            )

        HumanLabel(label)

        if not row["annotation_reason"].strip():
            raise ValueError("Missing annotation reason")

        if not row["annotator"].strip():
            raise ValueError("Missing annotator")

        selected.append({
            **reference,
            "human_label": label,
            "annotation_reason":
                row["annotation_reason"],
            "annotator": row["annotator"],
        })

    if not selected:
        raise ValueError("No labeled examples")

    return selected
