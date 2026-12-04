from evaluation.verification_schemas import (
    VerificationMetrics,
    HumanLabel,
)


def safe_divide(numerator, denominator):

    return (
        numerator / denominator
        if denominator
        else None
    )


def calculate_verification_metrics(
    labels,
    predictions,
):

    labels = list(labels)

    predictions = list(predictions)

    if len(labels) != len(predictions):

        raise ValueError(
            "Label and prediction counts differ"
        )

    if not labels:

        raise ValueError(
            "Evaluation dataset is empty"
        )

    tp = fp = tn = fn = 0

    for label, predicted in zip(
        labels,
        predictions,
        strict=True,
    ):

        actual = (
            HumanLabel(label)
            == HumanLabel.SUPPORTED
        )

        if not isinstance(predicted, bool):

            raise TypeError(
                "Predictions must be boolean"
            )

        if actual and predicted:
            tp += 1

        elif not actual and predicted:
            fp += 1

        elif actual and not predicted:
            fn += 1

        else:
            tn += 1

    total = tp + fp + tn + fn

    precision = safe_divide(tp, tp + fp)

    recall = safe_divide(tp, tp + fn)

    return VerificationMetrics(

        total_examples=total,

        true_positives=tp,

        false_positives=fp,

        true_negatives=tn,

        false_negatives=fn,

        accuracy=safe_divide(tp + tn, total),

        precision=precision,

        recall=recall,

        f1=safe_divide(
            2 * tp,
            2 * tp + fp + fn,
        ),

        false_acceptance_rate=safe_divide(
            fp,
            fp + tn,
        ),

        acceptance_rate=safe_divide(
            tp + fp,
            total,
        ),
    )
