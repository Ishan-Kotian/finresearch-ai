import json

from pathlib import Path

from evaluation.annotation_loader import (
    load_annotations,
)

from evaluation.verification_prediction_registry import (
    load_prediction_registry,
    match_predictions,
)

from evaluation.verification_metrics import (
    calculate_verification_metrics,
)

from evaluation.verification_calibration import (
    calibrate,
)


OUTPUT = Path(
    "data/evaluation/reports/"
    "verification_leaderboard.json"
)


def evaluate_method(records, method, threshold=0.8):

    labels = []

    predictions = []

    for row in records:

        labels.append(row["human_label"])

        prediction = row["predictions"][method]

        if method == "window_nli":

            accepted = prediction["supported"]

        else:

            accepted = (
                not prediction["truncated"]
                and prediction["entailment"] >= threshold
                and prediction["contradiction"] < 0.8
            )

        predictions.append(bool(accepted))

    return calculate_verification_metrics(
        labels,
        predictions,
    ).model_dump()


def qualifies(metrics):

    accepted = (
        metrics["true_positives"]
        + metrics["false_positives"]
    )

    return (
        metrics["precision"] is not None
        and metrics["recall"] is not None
        and metrics["false_acceptance_rate"] is not None
        and metrics["precision"] >= 0.95
        and metrics["false_acceptance_rate"] <= 0.05
        and accepted >= 5
    )


def build_leaderboard(records):

    if any(
        row["split"] != "development"
        for row in records
    ):
        raise ValueError("Development data required")

    leaderboard = []

    for method in [
        "raw_nli",
        "normalized_nli",
        "window_nli",
    ]:

        threshold = 0.8

        calibration_passed = None

        if method != "window_nli":

            calibration_records = [
                {
                    "human_label": row["human_label"],
                    "split": row["split"],
                    **row["predictions"][method],
                }
                for row in records
            ]

            calibration = calibrate(
                calibration_records
            )

            calibration_passed = (
                calibration["calibration_passed"]
            )

            if calibration_passed:

                threshold = (
                    calibration["selected"]["threshold"]
                )

        metrics = evaluate_method(
            records,
            method,
            threshold,
        )

        leaderboard.append({
            "method": method,
            "threshold": threshold,
            "calibration_passed": calibration_passed,
            "eligible": qualifies(metrics),
            **metrics,
        })

    eligible = [
        row for row in leaderboard
        if row["eligible"]
    ]

    selected = max(
        eligible,
        key=lambda row: (
            row["recall"],
            row["precision"],
            -row["false_acceptance_rate"],
        ),
        default=None,
    )

    return {
        "total_examples": len(records),
        "split": "development",
        "leaderboard": leaderboard,
        "selected_candidate": selected,
        "selection_passed": selected is not None,
        "production_approved": False,
    }


def main():

    annotations = load_annotations(
        split="development"
    )

    registry = load_prediction_registry()

    records = match_predictions(
        annotations,
        registry,
    )

    report = build_leaderboard(records)

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT.write_text(
        json.dumps(report, indent=2)
    )

    print("\nFINANCIAL VERIFICATION LEADERBOARD")

    for row in report["leaderboard"]:

        print("\nMETHOD:", row["method"])

        for key in [
            "threshold",
            "precision",
            "recall",
            "f1",
            "accuracy",
            "false_acceptance_rate",
            "eligible",
        ]:

            print(key, ":", row[key])

    print(
        "\nSELECTED CANDIDATE:",
        report["selected_candidate"],
    )

    print(
        "\nPRODUCTION APPROVED:",
        report["production_approved"],
    )

    print("\nREPORT:", OUTPUT)


if __name__ == "__main__":

    main()
