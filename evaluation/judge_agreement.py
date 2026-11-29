import json

import numpy as np
import pandas as pd

from evaluation.batch_judge import (
    OUTPUT_DIR,
    calculate_hash,
    load_candidate_pool,
    select_records,
    write_json,
)


def safe_divide(numerator, denominator):

    if denominator == 0:
        return None

    return float(
        numerator / denominator
    )


def validate_grades(values):

    values = np.asarray(values)

    if values.ndim != 1:

        raise ValueError(
            "Grades must be one-dimensional"
        )

    if not np.isin(
        values,
        [0, 1, 2, 3],
    ).all():

        raise ValueError(
            "Grades must be integers from 0 to 3"
        )

    return values.astype(int)


def confusion_matrix(human, ai):

    human = validate_grades(human)

    ai = validate_grades(ai)

    if len(human) != len(ai):

        raise ValueError(
            "Grade arrays must have equal length"
        )

    matrix = np.zeros(
        (4, 4),
        dtype=int,
    )

    for actual, predicted in zip(human, ai):

        matrix[actual, predicted] += 1

    return matrix


def cohen_kappa(matrix, weighted=False):

    total = matrix.sum()

    if total == 0:
        return None

    observed = matrix / total

    expected = np.outer(
        matrix.sum(axis=1),
        matrix.sum(axis=0),
    ) / total**2

    if weighted:

        weights = np.fromfunction(
            lambda i, j: ((i - j) / 3) ** 2,
            (4, 4),
        )

    else:

        weights = (
            np.ones((4, 4))
            - np.eye(4)
        )

    observed_disagreement = np.sum(
        weights * observed
    )

    expected_disagreement = np.sum(
        weights * expected
    )

    if expected_disagreement == 0:
        return None

    return float(
        1 - (
            observed_disagreement
            / expected_disagreement
        )
    )


def calculate_agreement(human, ai):

    human = validate_grades(human)

    ai = validate_grades(ai)

    if len(human) == 0:

        raise ValueError(
            "No paired annotations"
        )

    matrix = confusion_matrix(
        human,
        ai,
    )

    differences = np.abs(
        human - ai
    )

    human_binary = human >= 2

    ai_binary = ai >= 2

    tp = int(np.sum(
        human_binary & ai_binary
    ))

    fp = int(np.sum(
        ~human_binary & ai_binary
    ))

    fn = int(np.sum(
        human_binary & ~ai_binary
    ))

    tn = int(np.sum(
        ~human_binary & ~ai_binary
    ))

    precision = safe_divide(
        tp,
        tp + fp,
    )

    recall = safe_divide(
        tp,
        tp + fn,
    )

    f1 = safe_divide(
        2 * tp,
        2 * tp + fp + fn,
    )

    return {
        "paired_annotations": len(human),
        "exact_agreement": float(
            np.mean(human == ai)
        ),
        "within_one_agreement": float(
            np.mean(differences <= 1)
        ),
        "cohen_kappa": cohen_kappa(matrix),
        "quadratic_weighted_kappa": cohen_kappa(
            matrix,
            weighted=True,
        ),
        "mean_absolute_error": float(
            differences.mean()
        ),
        "mean_signed_error": float(
            (ai - human).mean()
        ),
        "severe_disagreements": int(
            np.sum(differences >= 2)
        ),
        "binary_precision": precision,
        "binary_recall": recall,
        "binary_f1": f1,
        "binary_accuracy": float(
            np.mean(human_binary == ai_binary)
        ),
        "binary_confusion": {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
        },
        "confusion_matrix": matrix.tolist(),
        "human_distribution": {
            str(grade): int(
                np.sum(human == grade)
            )
            for grade in range(4)
        },
        "ai_distribution": {
            str(grade): int(
                np.sum(ai == grade)
            )
            for grade in range(4)
        },
    }


def main():

    pilot_dir = OUTPUT_DIR / "pilot"

    ai_path = (
        pilot_dir / "combined_ai_labels.parquet"
    )

    human_path = (
        pilot_dir / "blind_human_labels.csv"
    )

    manifest = json.loads(
        (
            pilot_dir / "consolidated_manifest.json"
        ).read_text()
    )

    if calculate_hash(ai_path) != (
        manifest["ai_labels_sha256"]
    ):

        raise ValueError(
            "AI labels checksum mismatch"
        )

    ai = pd.read_parquet(ai_path)

    human = pd.read_csv(
        human_path,
        keep_default_na=False,
    )

    keys = [
        "query_id",
        "chunk_id",
    ]

    for data in [human, ai]:

        if data.duplicated(keys).any():

            raise ValueError(
                "Duplicate annotation keys"
            )

    pool = load_candidate_pool()

    pilot = select_records(
        pool,
        "pilot",
    )

    expected = set(
        pilot[keys].itertuples(
            index=False,
            name=None,
        )
    )

    for data in [human, ai]:

        actual = set(
            data[keys].itertuples(
                index=False,
                name=None,
            )
        )

        if actual != expected:

            raise ValueError(
                "Annotation keys do not match pilot"
            )

    human["human_relevance"] = pd.to_numeric(
        human["human_relevance"].replace(
            "",
            pd.NA,
        ),
        errors="raise",
    )

    paired = human.merge(
        ai,
        on=keys,
        how="inner",
        validate="one_to_one",
    )

    completed = paired[
        paired["human_relevance"].notna()
    ].copy()

    print("=" * 60)
    print("FINRESEARCH AI — HUMAN-AI AGREEMENT")
    print("=" * 60)

    print(
        "Completed human annotations:",
        len(completed),
        "/",
        len(paired),
    )

    if len(completed) != len(paired):

        print(
            "Complete all pilot annotations "
            "before calculating final agreement."
        )

        return

    report = calculate_agreement(
        completed["human_relevance"].to_numpy(),
        completed["ai_relevance"].to_numpy(),
    )

    report["human_labels_sha256"] = (
        calculate_hash(human_path)
    )

    report["ai_labels_sha256"] = (
        calculate_hash(ai_path)
    )

    report["scope"] = (
        "development_pilot"
    )

    completed["grade_difference"] = (
        completed["ai_relevance"]
        - completed["human_relevance"]
    )

    completed["absolute_difference"] = (
        completed["grade_difference"].abs()
    )

    disagreements = completed[
        completed["absolute_difference"] > 0
    ].sort_values(
        "absolute_difference",
        ascending=False,
    )

    disagreements.to_csv(
        pilot_dir / "disagreements.csv",
        index=False,
    )

    write_json(
        pilot_dir / "agreement_report.json",
        report,
    )

    print(
        json.dumps(
            report,
            indent=2,
        )
    )

    print("\nCONFUSION MATRIX")

    print(
        pd.DataFrame(
            report["confusion_matrix"],
            index=[
                "Human 0",
                "Human 1",
                "Human 2",
                "Human 3",
            ],
            columns=[
                "AI 0",
                "AI 1",
                "AI 2",
                "AI 3",
            ],
        )
    )


if __name__ == "__main__":

    main()
