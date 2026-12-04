import pytest

from evaluation.verification_leaderboard import (
    qualifies,
    evaluate_method,
    build_leaderboard,
)

from evaluation.verification_prediction_registry import (
    prediction_key,
    match_predictions,
    insert_unique,
)


def example(label, score, split="development"):

    prediction = {
        "entailment": score,
        "contradiction": 0.01,
        "truncated": False,
    }

    return {
        "human_label": label,
        "split": split,
        "predictions": {
            "raw_nli": prediction,
            "normalized_nli": prediction,
            "window_nli": {
                "supported": score >= 0.8,
            },
        },
    }


def test_stable_prediction_key():

    assert prediction_key(
        "question", "claim", "evidence"
    ) == prediction_key(
        "question", "claim", "evidence"
    )


def test_different_evidence_keys():

    assert prediction_key(
        "question", "claim", "evidence1"
    ) != prediction_key(
        "question", "claim", "evidence2"
    )


def test_conflicting_prediction():

    registry = {"key": 1}

    with pytest.raises(ValueError):

        insert_unique(registry, "key", 2)


def test_missing_prediction():

    examples = [{
        "example_id": "001",
        "question": "question",
        "claim": "claim",
        "evidence_text": "evidence",
    }]

    with pytest.raises(ValueError):

        match_predictions(
            examples,
            {"raw_nli": {}},
        )


@pytest.mark.parametrize(
    "method",
    ["raw_nli", "normalized_nli", "window_nli"],
)
def test_method_evaluation(method):

    records = [
        example("supported", 0.95),
        example("contradicted", 0.20),
    ]

    metrics = evaluate_method(
        records,
        method,
    )

    assert metrics["precision"] == 1.0

    assert metrics["recall"] == 1.0


def test_qualification_minimum_samples():

    metrics = evaluate_method(
        [example("supported", 0.95)],
        "raw_nli",
    )

    assert not qualifies(metrics)


def test_leaderboard_selection():

    records = [
        example("supported", 0.99)
        for _ in range(5)
    ] + [
        example("contradicted", 0.20)
        for _ in range(5)
    ]

    report = build_leaderboard(records)

    assert report["selection_passed"]

    assert report["selected_candidate"] is not None

    assert report["production_approved"] is False


def test_no_eligible_candidate():

    records = [
        example("contradicted", 0.99)
        for _ in range(5)
    ]

    report = build_leaderboard(records)

    assert report["selected_candidate"] is None


def test_test_split_rejected():

    with pytest.raises(ValueError):

        build_leaderboard([
            example(
                "supported",
                0.95,
                split="test",
            )
        ])


def test_truncated_prediction_blocked():

    row = example("supported", 0.99)

    row["predictions"]["raw_nli"]["truncated"] = True

    result = evaluate_method(
        [row],
        "raw_nli",
    )

    assert result["false_negatives"] == 1
