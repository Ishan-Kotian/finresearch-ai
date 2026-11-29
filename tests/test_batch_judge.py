import json

import pandas as pd
import pytest

from evaluation.batch_judge import (
    COMPANIES,
    select_records,
    record_key,
    append_jsonl,
    write_json,
    validate_run_manifest,
    summarize,
    load_completed,
)


@pytest.fixture
def sample_pool():

    rows = []

    for ticker in COMPANIES:

        for index in range(10):

            rows.append({
                "query_id": f"{ticker}-{index}",
                "chunk_id": f"{ticker}-chunk-{index}",
                "ticker": ticker,
                "split": (
                    "development"
                    if index < 8
                    else "test"
                ),
            })

    return pd.DataFrame(rows)


def test_pilot_size(sample_pool):

    pilot = select_records(
        sample_pool,
        "pilot",
    )

    assert len(pilot) == 20


def test_pilot_company_balance(sample_pool):

    pilot = select_records(
        sample_pool,
        "pilot",
    )

    assert (
        pilot["ticker"]
        .value_counts()
        .eq(4)
        .all()
    )


def test_no_test_leakage(sample_pool):

    pilot = select_records(
        sample_pool,
        "pilot",
    )

    assert (
        pilot["split"] == "development"
    ).all()


def test_deterministic_selection(sample_pool):

    first = select_records(
        sample_pool,
        "pilot",
    )

    second = select_records(
        sample_pool,
        "pilot",
    )

    pd.testing.assert_frame_equal(
        first,
        second,
    )


def test_development_selection(sample_pool):

    selected = select_records(
        sample_pool,
        "development",
    )

    assert len(selected) == 40


def test_invalid_mode(sample_pool):

    with pytest.raises(ValueError):

        select_records(
            sample_pool,
            "invalid",
        )


def test_record_key():

    assert record_key({
        "query_id": "q1",
        "chunk_id": "c1",
    }) == ("q1", "c1")


def test_append_jsonl(tmp_path):

    path = tmp_path / "test.jsonl"

    append_jsonl(path, {"id": 1})

    append_jsonl(path, {"id": 2})

    rows = [
        json.loads(line)
        for line in path.read_text().splitlines()
    ]

    assert rows == [
        {"id": 1},
        {"id": 2},
    ]


def test_atomic_json_write(tmp_path):

    path = tmp_path / "report.json"

    write_json(path, {"count": 10})

    assert json.loads(
        path.read_text()
    ) == {"count": 10}


def test_manifest_resume(tmp_path):

    path = tmp_path / "manifest.json"

    identity = {"model": "qwen3:8b"}

    validate_run_manifest(
        path,
        identity,
    )

    validate_run_manifest(
        path,
        identity,
    )


def test_manifest_mismatch(tmp_path):

    path = tmp_path / "manifest.json"

    validate_run_manifest(
        path,
        {"version": 1},
    )

    with pytest.raises(ValueError):

        validate_run_manifest(
            path,
            {"version": 2},
        )


def test_empty_checkpoint(tmp_path):

    assert load_completed(
        tmp_path / "missing.jsonl"
    ) == {}


def test_corrupted_checkpoint(tmp_path):

    path = tmp_path / "judgments.jsonl"

    path.write_text("invalid json\n")

    with pytest.raises(ValueError):

        load_completed(path)


def test_summary():

    completed = {
        ("q1", "c1"): {
            "relevance": 3,
            "latency_ms": 1000,
            "prompt_tokens": 100,
            "completion_tokens": 50,
        },
        ("q1", "c2"): {
            "relevance": 1,
            "latency_ms": 2000,
            "prompt_tokens": 200,
            "completion_tokens": 60,
        },
    }

    report = summarize(
        completed,
        total=4,
    )

    assert report["completed"] == 2

    assert report["remaining"] == 2

    assert report["completion_percentage"] == 50

    assert report["mean_latency_ms"] == 1500

    assert report["relevance_distribution"]["3"] == 1

    assert report["total_prompt_tokens"] == 300
