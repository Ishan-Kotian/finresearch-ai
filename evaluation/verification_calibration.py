from evaluation.verification_metrics import (
    calculate_verification_metrics,
)


THRESHOLDS = [
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    0.98,
]


def evaluate_threshold(
    records,
    threshold,
    contradiction_threshold=0.8,
):

    if not 0.5 < threshold <= 1:

        raise ValueError("Invalid threshold")

    labels = []

    predictions = []

    for record in records:

        labels.append(record["human_label"])

        predictions.append(
            bool(
                not record["truncated"]
                and record["entailment"] >= threshold
                and record["contradiction"]
                < contradiction_threshold
            )
        )

    metrics = calculate_verification_metrics(
        labels,
        predictions,
    )

    return {
        "threshold": threshold,
        **metrics.model_dump(),
    }


def calibrate(
    records,
    minimum_precision=0.95,
    maximum_false_acceptance=0.05,
    minimum_accepted=5,
):

    records = list(records)

    if not records:

        raise ValueError("No calibration records")

    if any(
        row["split"] != "development"
        for row in records
    ):

        raise ValueError(
            "Calibration requires development data only"
        )

    results = [
        evaluate_threshold(records, threshold)
        for threshold in THRESHOLDS
    ]

    eligible = [

        row for row in results

        if row["precision"] is not None

        and row["recall"] is not None

        and row["false_acceptance_rate"] is not None

        and row["precision"] >= minimum_precision

        and row["false_acceptance_rate"]
        <= maximum_false_acceptance

        and (
            row["true_positives"]
            + row["false_positives"]
        ) >= minimum_accepted
    ]

    selected = max(
        eligible,
        key=lambda row: (
            row["recall"],
            row["precision"],
            row["threshold"],
        ),
        default=None,
    )

    return {
        "selected": selected,
        "results": results,
        "calibration_passed": selected is not None,
    }
