import pytest

from evaluation.verification_metrics import (
    calculate_verification_metrics,
)

from evaluation.verification_calibration import (
    calibrate,
    evaluate_threshold,
)


def test_perfect_predictions():

    result = calculate_verification_metrics(
        ["supported", "contradicted"],
        [True, False],
    )

    assert result.precision == 1.0

    assert result.recall == 1.0

    assert result.false_acceptance_rate == 0.0


def test_false_acceptance():

    result = calculate_verification_metrics(
        ["supported", "contradicted"],
        [True, True],
    )

    assert result.precision == 0.5

    assert result.false_acceptance_rate == 1.0


def test_false_negative():

    result = calculate_verification_metrics(
        ["supported", "contradicted"],
        [False, False],
    )

    assert result.recall == 0.0

    assert result.precision is None


def test_insufficient_is_negative():

    result = calculate_verification_metrics(
        ["insufficient_evidence"],
        [True],
    )

    assert result.false_positives == 1


def test_empty_dataset():

    with pytest.raises(ValueError):

        calculate_verification_metrics([], [])


def test_count_mismatch():

    with pytest.raises(ValueError):

        calculate_verification_metrics(
            ["supported"],
            [],
        )


def test_invalid_label():

    with pytest.raises(ValueError):

        calculate_verification_metrics(
            ["invalid"],
            [True],
        )


def test_invalid_prediction():

    with pytest.raises(TypeError):

        calculate_verification_metrics(
            ["supported"],
            ["true"],
        )


def row(label, entailment, split="development",
        truncated=False):

    return {
        "human_label": label,
        "entailment": entailment,
        "contradiction": 0.01,
        "truncated": truncated,
        "split": split,
    }


def test_threshold_evaluation():

    records = [
        row("supported", 0.95),
        row("contradicted", 0.70),
    ]

    result = evaluate_threshold(records, 0.8)

    assert result["accuracy"] == 1.0


def test_truncated_evidence():

    records = [
        row("supported", 0.99, truncated=True),
    ]

    result = evaluate_threshold(records, 0.8)

    assert result["false_negatives"] == 1


def test_test_split_rejected():

    with pytest.raises(ValueError):

        calibrate([
            row("supported", 0.95, split="test"),
        ])


def test_calibration_success():

    records = [

        row("supported", 0.99)

        for _ in range(5)

    ] + [

        row("contradicted", 0.65)

        for _ in range(5)
    ]

    result = calibrate(records)

    assert result["calibration_passed"]

    assert result["selected"]["precision"] == 1.0


def test_calibration_failure():

    records = [

        row("contradicted", 0.99)

        for _ in range(5)
    ]

    result = calibrate(records)

    assert result["selected"] is None


def test_minimum_accepted():

    records = [
        row("supported", 0.99),
        row("contradicted", 0.60),
    ]

    result = calibrate(records)

    assert not result["calibration_passed"]
