import pytest

from evaluation.consolidate_development import (
    validate_coverage,
    validate_calibration,
    normalize_judgment,
    hash_text,
)


def make_key(chunk_id):

    return {
        "query_id": "AAPL-001",
        "chunk_id": chunk_id,
    }


def make_source():

    return {
        "query_id": "AAPL-001",
        "chunk_id": "chunk-001",
        "ticker": "AAPL",
        "split": "development",
        "query": "What drives revenue?",
        "category": "revenue",
        "difficulty": "medium",
        "document_id": "doc-001",
        "form": "10-K",
        "filing_date": "2025-11-01",
        "section_name": "Management Discussion",
        "source_url": "https://www.sec.gov/",
        "text": "Revenue increased by 15%.",
    }


def make_judgment(version="2.0.0"):

    source = make_source()

    result = {
        **source,
        "relevance": 3,
        "explanation": "Direct financial evidence.",
        "judge_version": version,
        "model": "qwen3:8b",
        "model_digest": "test-digest",
        "prompt_version": version,
        "prompt_sha256": "prompt-hash",
        "input_sha256": "input-hash",
        "passage_sha256": hash_text(source["text"]),
        "latency_ms": 4000,
        "judged_at": "2026-12-01T00:00:00Z",
    }

    if version == "2.0.0":

        result.update({
            "evidence_quote": source["text"],
            "source_start_offset": 0,
            "source_end_offset": len(source["text"]),
        })

    else:

        result["evidence"] = [{
            "span_id": "S001",
            "start_offset": 0,
            "end_offset": len(source["text"]),
            "text": source["text"],
        }]

    return result


def make_calibration():

    return {
        "total_sample": 50,
        "completed": 50,
        "remaining": 0,
        "metrics": {
            "exact_agreement": 0.80,
            "within_one_grade": 1.0,
            "binary_agreement": 0.94,
            "mean_absolute_difference": 0.20,
            "severe_disagreements": 0,
            "agreement_metrics": {
                "cohen_kappa": 0.72,
                "quadratic_weighted_kappa": 0.92,
            },
        },
    }


def test_complete_coverage():

    a, b = make_key("a"), make_key("b")

    assert validate_coverage(
        [a, b], [a], [b]
    )


def test_missing_coverage():

    a, b = make_key("a"), make_key("b")

    with pytest.raises(ValueError):

        validate_coverage([a, b], [a], [])


def test_unexpected_key():

    a, b = make_key("a"), make_key("b")

    with pytest.raises(ValueError):

        validate_coverage([a], [a], [b])


def test_overlapping_versions():

    a = make_key("a")

    with pytest.raises(ValueError):

        validate_coverage([a], [a], [a])


def test_duplicate_v2():

    a = make_key("a")

    with pytest.raises(ValueError):

        validate_coverage([a], [a, a], [])


def test_duplicate_v3():

    a = make_key("a")

    with pytest.raises(ValueError):

        validate_coverage([a], [], [a, a])


def test_duplicate_pool():

    a = make_key("a")

    with pytest.raises(ValueError):

        validate_coverage([a, a], [a], [])


def test_calibration_passes():

    checks = validate_calibration(
        make_calibration()
    )

    assert all(checks.values())


def test_incomplete_calibration():

    report = make_calibration()

    report["completed"] = 49

    with pytest.raises(ValueError):

        validate_calibration(report)


def test_low_agreement_rejected():

    report = make_calibration()

    report["metrics"]["exact_agreement"] = 0.50

    with pytest.raises(ValueError):

        validate_calibration(report)


def test_normalize_v2():

    result = normalize_judgment(
        make_judgment(),
        make_source(),
        "2.0.0",
    )

    assert result["relevance"] == 3

    assert result["evidence_count"] == 1

    assert result["is_relevant"]


def test_normalize_v3():

    result = normalize_judgment(
        make_judgment("3.0.0"),
        make_source(),
        "3.0.0",
    )

    assert result["judge_version"] == "3.0.0"

    assert result["evidence_count"] == 1


def test_provisional_label_preserved():

    result = normalize_judgment(
        make_judgment(),
        make_source(),
        "2.0.0",
    )

    assert result["label_source"] == "provisional_ai"

    assert result["human_validated"] is False


def test_test_split_rejected():

    source = make_source()

    source["split"] = "test"

    with pytest.raises(ValueError):

        normalize_judgment(
            make_judgment(),
            source,
            "2.0.0",
        )


def test_invalid_grade():

    judgment = make_judgment()

    judgment["relevance"] = 4

    with pytest.raises(ValueError):

        normalize_judgment(
            judgment,
            make_source(),
            "2.0.0",
        )


def test_string_grade_rejected():

    judgment = make_judgment()

    judgment["relevance"] = "3"

    with pytest.raises(ValueError):

        normalize_judgment(
            judgment,
            make_source(),
            "2.0.0",
        )


def test_passage_hash_mismatch():

    judgment = make_judgment()

    judgment["passage_sha256"] = "invalid"

    with pytest.raises(ValueError):

        normalize_judgment(
            judgment,
            make_source(),
            "2.0.0",
        )


def test_evidence_mismatch():

    judgment = make_judgment()

    judgment["evidence_quote"] = "Revenue fell."

    with pytest.raises(ValueError):

        normalize_judgment(
            judgment,
            make_source(),
            "2.0.0",
        )


def test_relevant_without_evidence():

    judgment = make_judgment()

    judgment["evidence_quote"] = ""

    with pytest.raises(ValueError):

        normalize_judgment(
            judgment,
            make_source(),
            "2.0.0",
        )


def test_irrelevant_with_evidence():

    judgment = make_judgment()

    judgment["relevance"] = 0

    with pytest.raises(ValueError):

        normalize_judgment(
            judgment,
            make_source(),
            "2.0.0",
        )
