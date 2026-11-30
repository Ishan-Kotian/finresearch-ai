import sqlite3

import pytest

from evaluation.checkpoint_store import (
    JudgmentCheckpointStore,
)


def make_judgment():

    return {
        "query_id": "AAPL-001",
        "chunk_id": "chunk-001",
        "relevance": 3,
        "evidence_quote": "Revenue increased.",
    }


def test_initialize(tmp_path):

    with JudgmentCheckpointStore(
        tmp_path / "checkpoint.db"
    ) as store:

        assert store.count_completed() == 0


def test_save_judgment(tmp_path):

    with JudgmentCheckpointStore(
        tmp_path / "checkpoint.db"
    ) as store:

        store.save_judgment(
            make_judgment()
        )

        assert store.count_completed() == 1


def test_completed_keys(tmp_path):

    with JudgmentCheckpointStore(
        tmp_path / "checkpoint.db"
    ) as store:

        store.save_judgment(
            make_judgment()
        )

        assert store.completed_keys() == {
            ("AAPL-001", "chunk-001")
        }


def test_duplicate_prevention(tmp_path):

    with JudgmentCheckpointStore(
        tmp_path / "checkpoint.db"
    ) as store:

        store.save_judgment(
            make_judgment()
        )

        with pytest.raises(
            sqlite3.IntegrityError
        ):

            store.save_judgment(
                make_judgment()
            )

        assert store.count_completed() == 1


def test_resume(tmp_path):

    path = tmp_path / "checkpoint.db"

    with JudgmentCheckpointStore(path) as store:

        store.save_judgment(
            make_judgment()
        )

    with JudgmentCheckpointStore(path) as store:

        assert store.count_completed() == 1


def test_load_judgments(tmp_path):

    with JudgmentCheckpointStore(
        tmp_path / "checkpoint.db"
    ) as store:

        store.save_judgment(
            make_judgment()
        )

        assert store.load_judgments() == [
            make_judgment()
        ]


def test_matching_identity(tmp_path):

    path = tmp_path / "checkpoint.db"

    identity = {
        "model": "qwen3:8b",
        "version": "2.0.0",
    }

    with JudgmentCheckpointStore(path) as store:

        store.validate_run_identity(
            identity
        )

    with JudgmentCheckpointStore(path) as store:

        store.validate_run_identity(
            identity
        )


def test_identity_mismatch(tmp_path):

    with JudgmentCheckpointStore(
        tmp_path / "checkpoint.db"
    ) as store:

        store.validate_run_identity({
            "version": "2.0.0"
        })

        with pytest.raises(ValueError):

            store.validate_run_identity({
                "version": "3.0.0"
            })


def test_failure_logging(tmp_path):

    with JudgmentCheckpointStore(
        tmp_path / "checkpoint.db"
    ) as store:

        store.save_failure(
            "AAPL-001",
            "chunk-001",
            ValueError("Invalid quotation"),
        )

        assert store.count_failures() == 1

        assert store.count_completed() == 0


def test_failed_record_can_be_retried(tmp_path):

    with JudgmentCheckpointStore(
        tmp_path / "checkpoint.db"
    ) as store:

        store.save_failure(
            "AAPL-001",
            "chunk-001",
            ValueError("Invalid quotation"),
        )

        store.save_judgment(
            make_judgment()
        )

        assert store.count_completed() == 1

        assert store.count_failures() == 1


def test_distinct_chunks(tmp_path):

    with JudgmentCheckpointStore(
        tmp_path / "checkpoint.db"
    ) as store:

        first = make_judgment()

        second = {
            **first,
            "chunk_id": "chunk-002",
        }

        store.save_judgment(first)
        store.save_judgment(second)

        assert store.count_completed() == 2


def test_identity_key_order(tmp_path):

    with JudgmentCheckpointStore(
        tmp_path / "checkpoint.db"
    ) as store:

        store.validate_run_identity({
            "a": 1,
            "b": 2,
        })

        store.validate_run_identity({
            "b": 2,
            "a": 1,
        })
