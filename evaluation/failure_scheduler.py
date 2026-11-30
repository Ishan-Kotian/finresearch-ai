from collections import Counter


SCHEDULER_VERSION = "1.0.0"
DEFAULT_MAX_FAILURES = 2


def record_key(record):

    return (
        record["query_id"],
        record["chunk_id"],
    )


def load_failure_counts(store):

    rows = store.connection.execute(
        """
        SELECT
            query_id,
            chunk_id,
            COUNT(*)
        FROM failures
        GROUP BY query_id, chunk_id
        """
    ).fetchall()

    return {
        (query_id, chunk_id): count
        for query_id, chunk_id, count in rows
    }


def build_schedule(
    records,
    completed_keys,
    failure_counts,
    max_failures=DEFAULT_MAX_FAILURES,
    include_retries=False,
):

    if max_failures < 1:

        raise ValueError(
            "max_failures must be positive"
        )

    fresh = []
    retryable = []
    quarantined = []
    completed = []

    seen = set()

    for record in records:

        key = record_key(record)

        if key in seen:

            raise ValueError(
                f"Duplicate record: {key}"
            )

        seen.add(key)

        attempts = failure_counts.get(
            key,
            0,
        )

        if attempts < 0:

            raise ValueError(
                "Negative failure count"
            )

        if key in completed_keys:

            completed.append(record)

        elif attempts == 0:

            fresh.append(record)

        elif attempts < max_failures:

            retryable.append(record)

        else:

            quarantined.append(record)

    retryable.sort(
        key=lambda row: (
            failure_counts[record_key(row)],
            record_key(row),
        )
    )

    scheduled = list(fresh)

    if include_retries:

        scheduled.extend(retryable)

    return {
        "scheduled": scheduled,
        "fresh": fresh,
        "retryable": retryable,
        "quarantined": quarantined,
        "completed": completed,
    }


def summarize_schedule(schedule):

    return {
        name: len(records)
        for name, records in schedule.items()
    }


def build_review_queue(
    records,
    completed_keys,
    failure_counts,
    max_failures=DEFAULT_MAX_FAILURES,
):

    queue = []

    for record in records:

        key = record_key(record)

        if key in completed_keys:

            continue

        attempts = failure_counts.get(
            key,
            0,
        )

        if attempts == 0:

            continue

        queue.append({
            "query_id": key[0],
            "chunk_id": key[1],
            "ticker": record["ticker"],
            "failure_attempts": attempts,
            "status": (
                "quarantined"
                if attempts >= max_failures
                else "retryable"
            ),
            "query": record["query"],
            "text": record["text"],
            "source_url": record["source_url"],
        })

    return queue
