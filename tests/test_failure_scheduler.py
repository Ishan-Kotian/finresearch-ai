import pytest

from evaluation.failure_scheduler import (
    record_key,
    build_schedule,
    summarize_schedule,
    load_failure_counts,
    build_review_queue,
)

from evaluation.checkpoint_store import (
    JudgmentCheckpointStore,
)


def make_record(index):

    return {
        "query_id": "AAPL-001",
        "chunk_id": f"chunk-{index}",
        "ticker": "AAPL",
        "query": "What drives iPhone sales?",
        "text": "Financial evidence.",
        "source_url": "https://www.sec.gov/",
    }


def test_all_fresh():

    records = [
        make_record(i)
        for i in range(5)
    ]

    schedule = build_schedule(
        records,
        set(),
        {},
    )

    assert len(schedule["fresh"]) == 5

    assert len(schedule["scheduled"]) == 5


def test_skip_completed():

    records = [
        make_record(1),
        make_record(2),
    ]

    schedule = build_schedule(
        records,
        {record_key(records[0])},
        {},
    )

    assert schedule["scheduled"] == [
        records[1]
    ]


def test_defer_failed():

    record = make_record(1)

    schedule = build_schedule(
        [record],
        set(),
        {record_key(record): 1},
    )

    assert len(schedule["retryable"]) == 1

    assert schedule["scheduled"] == []


def test_quarantine():

    record = make_record(1)

    schedule = build_schedule(
        [record],
        set(),
        {record_key(record): 3},
        max_failures=2,
    )

    assert len(schedule["quarantined"]) == 1


def test_fresh_before_retries():

    failed = make_record(1)
    fresh = make_record(2)

    schedule = build_schedule(
        [failed, fresh],
        set(),
        {record_key(failed): 1},
        include_retries=True,
    )

    assert schedule["scheduled"] == [
        fresh,
        failed,
    ]


def test_quarantine_not_retried():

    record = make_record(1)

    schedule = build_schedule(
        [record],
        set(),
        {record_key(record): 5},
        include_retries=True,
    )

    assert schedule["scheduled"] == []


def test_completed_overrides_failure():

    record = make_record(1)

    key = record_key(record)

    schedule = build_schedule(
        [record],
        {key},
        {key: 5},
    )

    assert len(schedule["completed"]) == 1

    assert schedule["quarantined"] == []


def test_duplicate_records():

    record = make_record(1)

    with pytest.raises(ValueError):

        build_schedule(
            [record, record],
            set(),
            {},
        )


def test_invalid_max_failures():

    with pytest.raises(ValueError):

        build_schedule(
            [],
            set(),
            {},
            max_failures=0,
        )


def test_negative_failure_count():

    record = make_record(1)

    with pytest.raises(ValueError):

        build_schedule(
            [record],
            set(),
            {record_key(record): -1},
        )


def test_schedule_summary():

    records = [
        make_record(i)
        for i in range(4)
    ]

    schedule = build_schedule(
        records,
        {record_key(records[0])},
        {
            record_key(records[1]): 1,
            record_key(records[2]): 3,
        },
    )

    assert summarize_schedule(schedule) == {
        "scheduled": 1,
        "fresh": 1,
        "retryable": 1,
        "quarantined": 1,
        "completed": 1,
    }


def test_load_failure_counts(tmp_path):

    with JudgmentCheckpointStore(
        tmp_path / "test.sqlite3"
    ) as store:

        for _ in range(3):

            store.save_failure(
                "AAPL-001",
                "chunk-1",
                ValueError("Invalid quote"),
            )

        counts = load_failure_counts(store)

        assert counts == {
            ("AAPL-001", "chunk-1"): 3
        }


def test_review_queue():

    records = [
        make_record(i)
        for i in range(3)
    ]

    queue = build_review_queue(
        records,
        {record_key(records[0])},
        {
            record_key(records[0]): 3,
            record_key(records[1]): 4,
            record_key(records[2]): 1,
        },
    )

    assert len(queue) == 2

    assert queue[0]["status"] == "quarantined"

    assert queue[1]["status"] == "retryable"


def test_retry_order():

    first = make_record(1)
    second = make_record(2)

    schedule = build_schedule(
        [first, second],
        set(),
        {
            record_key(first): 2,
            record_key(second): 1,
        },
        max_failures=3,
        include_retries=True,
    )

    assert schedule["scheduled"] == [
        second,
        first,
    ]


def test_empty_dataset():

    schedule = build_schedule(
        [],
        set(),
        {},
    )

    assert all(
        not records
        for records in schedule.values()
    )
