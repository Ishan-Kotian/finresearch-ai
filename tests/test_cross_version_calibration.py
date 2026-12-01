import pytest

from evaluation.cross_version_calibration import (
    COMPANIES,
    select_calibration_sample,
    build_comparison,
    summarize_comparisons,
)


def make_judgments():

    return [
        {
            "query_id": f"{ticker}-001",
            "chunk_id": f"{ticker}-chunk-{i}",
            "ticker": ticker,
            "split": "development",
            "relevance": i % 4,
            "explanation": "Financial evidence.",
        }
        for ticker in COMPANIES
        for i in range(20)
    ]


def make_comparison(v2, v3):

    baseline = {
        "query_id": "AAPL-001",
        "chunk_id": "chunk-001",
        "ticker": "AAPL",
        "relevance": v2,
        "explanation": "V2 explanation.",
    }

    candidate = {
        **baseline,
        "relevance": v3,
        "explanation": "V3 explanation.",
        "evidence_ids": ["S001"] if v3 >= 2 else [],
        "source_url": "https://www.sec.gov/",
    }

    return build_comparison(
        baseline,
        candidate,
    )


def test_sample_size():

    sample = select_calibration_sample(
        make_judgments()
    )

    assert len(sample) == 50


def test_balanced_company_sampling():

    sample = select_calibration_sample(
        make_judgments()
    )

    for ticker in COMPANIES:

        assert sum(
            row["ticker"] == ticker
            for row in sample
        ) == 10


def test_reproducible_sampling():

    judgments = make_judgments()

    assert select_calibration_sample(
        judgments
    ) == select_calibration_sample(
        judgments
    )


def test_duplicate_candidates_rejected():

    judgments = make_judgments()

    judgments.append(judgments[0])

    with pytest.raises(ValueError):

        select_calibration_sample(
            judgments
        )


def test_test_split_rejected():

    judgments = make_judgments()

    judgments[0]["split"] = "test"

    with pytest.raises(ValueError):

        select_calibration_sample(
            judgments
        )


def test_insufficient_company_samples():

    with pytest.raises(ValueError):

        select_calibration_sample(
            make_judgments(),
            samples_per_company=30,
        )


def test_exact_agreement():

    result = make_comparison(3, 3)

    assert result["exact_agreement"]

    assert result["grade_difference"] == 0


def test_grade_increase():

    result = make_comparison(1, 3)

    assert result["grade_difference"] == 2

    assert not result["within_one_grade"]


def test_grade_decrease():

    result = make_comparison(3, 1)

    assert result["grade_difference"] == -2


def test_binary_agreement():

    result = make_comparison(2, 3)

    assert result["binary_agreement"]


def test_binary_disagreement():

    result = make_comparison(1, 2)

    assert not result["binary_agreement"]


def test_perfect_agreement_summary():

    rows = [
        make_comparison(i, i)
        for i in range(4)
    ]

    report = summarize_comparisons(rows)

    assert report["exact_agreement"] == 1.0

    assert report["binary_agreement"] == 1.0

    assert report["mean_absolute_difference"] == 0


def test_severe_disagreement():

    rows = [
        make_comparison(0, 3),
        make_comparison(3, 0),
    ]

    report = summarize_comparisons(rows)

    assert report["severe_disagreements"] == 2

    assert report["mean_signed_difference"] == 0


def test_confusion_matrix():

    rows = [
        make_comparison(0, 1),
        make_comparison(2, 3),
    ]

    report = summarize_comparisons(rows)

    assert report["confusion_matrix"][0][1] == 1

    assert report["confusion_matrix"][2][3] == 1


def test_empty_comparisons():

    with pytest.raises(ValueError):

        summarize_comparisons([])
