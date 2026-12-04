import hashlib
import json
import random

from pathlib import Path
from collections import Counter

import pandas as pd

from evaluation.verification_schemas import (
    VerificationExample,
)


ROOT = Path("data/evaluation")

INPUT = (
    ROOT / "reports"
    / "verification_diagnostics_baseline.json"
)

OUTPUT = ROOT / "verification_annotations"

SEED = 42


def stable_id(*values):

    payload = json.dumps(
        values,
        ensure_ascii=False,
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def build_dataset(report):

    examples = {}

    for record in report["records"]:

        question = record["question"]

        claim = record["claim"]

        group_id = stable_id(question)[:16]

        for eid, source in record["evidence"].items():

            example_id = stable_id(
                question,
                claim,
                source["text"],
                source["source_url"],
            )[:24]

            examples[example_id] = VerificationExample(

                example_id=example_id,

                group_id=group_id,

                question=question,

                claim=claim,

                evidence_id=eid,

                evidence_text=source["text"],

                ticker=source["ticker"],

                source_url=source["source_url"],

                split="unassigned",
            )

    rows = list(examples.values())

    groups = sorted({
        row.group_id for row in rows
    })

    if len(groups) < 2:

        raise ValueError(
            "At least two question groups are required"
        )

    rng = random.Random(SEED)

    rng.shuffle(groups)

    cutoff = max(
        1,
        min(len(groups) - 1, int(len(groups) * 0.6)),
    )

    development_groups = set(groups[:cutoff])

    for row in rows:

        row.split = (
            "development"
            if row.group_id in development_groups
            else "test"
        )

    rng.shuffle(rows)

    return rows


def main():

    report = json.loads(INPUT.read_text())

    examples = build_dataset(report)

    if not examples:
        raise ValueError("No examples generated")

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = [
        row.model_dump(mode="json")
        for row in examples
    ]

    path = OUTPUT / "verification_dataset.jsonl"

    annotation_path = OUTPUT / "human_annotations.csv"

    if path.exists() or annotation_path.exists():

        raise FileExistsError(
            "Annotation dataset already exists. "
            "Existing human labels will not be overwritten."
        )

    with path.open("w") as file:

        for row in records:

            file.write(
                json.dumps(row, ensure_ascii=False)
                + "\n"
            )

    pd.DataFrame(records).to_csv(
        annotation_path,
        index=False,
    )

    print("\nVERIFICATION DATASET")

    print("Total examples:", len(examples))

    print(
        "Unique questions:",
        len({row.group_id for row in examples}),
    )

    print(
        "Split distribution:",
        dict(Counter(row.split for row in examples)),
    )

    print(
        "Company distribution:",
        dict(Counter(row.ticker for row in examples)),
    )

    print("\nANNOTATION FILE:", annotation_path)


if __name__ == "__main__":

    main()
