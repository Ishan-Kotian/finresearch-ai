import numpy as np
import pytest

from evaluation.judge_agreement import (
    calculate_agreement,
    confusion_matrix,
    cohen_kappa,
    validate_grades,
)


def test_perfect_agreement():

    report = calculate_agreement(
        [0, 1, 2, 3],
        [0, 1, 2, 3],
    )

    assert report["exact_agreement"] == 1

    assert report["cohen_kappa"] == pytest.approx(1)

    assert report[
        "quadratic_weighted_kappa"
    ] == pytest.approx(1)

    assert report["mean_absolute_error"] == 0


def test_complete_disagreement():

    report = calculate_agreement(
        [0, 0, 3, 3],
        [3, 3, 0, 0],
    )

    assert report["exact_agreement"] == 0

    assert report["cohen_kappa"] == pytest.approx(-1)

    assert report[
        "quadratic_weighted_kappa"
    ] == pytest.approx(-1)

    assert report["severe_disagreements"] == 4


def test_adjacent_disagreements():

    report = calculate_agreement(
        [0, 1, 2, 3],
        [1, 2, 3, 2],
    )

    assert report["within_one_agreement"] == 1

    assert report["mean_absolute_error"] == 1

    assert report["severe_disagreements"] == 0


def test_binary_metrics():

    report = calculate_agreement(
        [0, 1, 2, 3],
        [0, 2, 1, 3],
    )

    assert report["binary_precision"] == 0.5

    assert report["binary_recall"] == 0.5

    assert report["binary_f1"] == 0.5


def test_confusion_matrix_orientation():

    matrix = confusion_matrix(
        [0, 1, 2, 3],
        [1, 1, 3, 3],
    )

    assert matrix[0, 1] == 1

    assert matrix[2, 3] == 1

    assert matrix.sum() == 4


def test_signed_error():

    report = calculate_agreement(
        [0, 1, 2],
        [1, 2, 3],
    )

    assert report["mean_signed_error"] == 1


def test_undefined_kappa():

    matrix = confusion_matrix(
        [2, 2, 2],
        [2, 2, 2],
    )

    assert cohen_kappa(matrix) is None


def test_empty_matrix():

    assert cohen_kappa(
        np.zeros((4, 4))
    ) is None


def test_empty_annotations():

    with pytest.raises(ValueError):

        calculate_agreement([], [])


def test_mismatched_lengths():

    with pytest.raises(ValueError):

        calculate_agreement(
            [0, 1],
            [0],
        )


@pytest.mark.parametrize(
    "grades",
    [
        [-1, 2],
        [4, 1],
        [1.5, 2],
        [np.nan, 2],
    ],
)
def test_invalid_grades(grades):

    with pytest.raises(ValueError):

        validate_grades(grades)


def test_undefined_binary_precision():

    report = calculate_agreement(
        [2, 3],
        [0, 1],
    )

    assert report["binary_precision"] is None

    assert report["binary_recall"] == 0

    assert report["binary_f1"] == 0
