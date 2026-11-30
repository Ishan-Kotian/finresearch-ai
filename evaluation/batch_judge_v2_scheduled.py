import argparse
import fcntl
import json
import time

from datetime import datetime, timezone

from evaluation.batch_judge import (
    calculate_hash,
    write_json,
)

from evaluation.batch_judge_v2 import (
    RUN_DIR,
    select_development_records,
    build_run_identity,
    verify_model,
    validate_checkpoint,
    export_artifacts,
)

from evaluation.checkpoint_store import (
    JudgmentCheckpointStore,
)

from evaluation.llm_judge_v2 import (
    FinancialLLMJudgeV2,
)

from evaluation.failure_scheduler import (
    SCHEDULER_VERSION,
    DEFAULT_MAX_FAILURES,
    record_key,
    load_failure_counts,
    build_schedule,
    summarize_schedule,
    build_review_queue,
)

from config.settings import BASE_DIR


def save_scheduler_artifacts(
    store,
    records,
    max_failures,
    include_retries,
    session_attempted,
    session_completed,
):

    completed = store.completed_keys()

    failures = load_failure_counts(store)

    schedule = build_schedule(
        records=records,
        completed_keys=completed,
        failure_counts=failures,
        max_failures=max_failures,
        include_retries=include_retries,
    )

    review_queue = build_review_queue(
        records=records,
        completed_keys=completed,
        failure_counts=failures,
        max_failures=max_failures,
    )

    report = {
        "scheduler_version": SCHEDULER_VERSION,
        "scheduler_sha256": calculate_hash(
            BASE_DIR
            / "evaluation/failure_scheduler.py"
        ),
        "orchestrator_sha256": calculate_hash(
            BASE_DIR
            / "evaluation/batch_judge_v2_scheduled.py"
        ),
        "max_failures": max_failures,
        "include_retries": include_retries,
        "total_records": len(records),
        "completed": len(completed),
        "remaining": len(records) - len(completed),
        "unattempted": len(schedule["fresh"]),
        "retryable": len(schedule["retryable"]),
        "quarantined": len(schedule["quarantined"]),
        "historical_failure_events": (
            store.count_failures()
        ),
        "session_attempted": session_attempted,
        "session_completed": session_completed,
        "session_failed": (
            session_attempted - session_completed
        ),
        "updated_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    write_json(
        RUN_DIR / "scheduler_summary.json",
        report,
    )

    write_json(
        RUN_DIR / "review_queue.json",
        review_queue,
    )

    return report


def run_batch(
    limit=None,
    include_retries=False,
    max_failures=DEFAULT_MAX_FAILURES,
    dry_run=False,
):

    RUN_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = select_development_records()

    lookup = {
        record_key(row): row
        for row in records
    }

    start = time.perf_counter()

    session_attempted = 0
    session_completed = 0

    print("=" * 60)
    print("FINRESEARCH AI — SCHEDULED JUDGE V2")
    print("=" * 60)

    with (RUN_DIR / ".run.lock").open("a") as lock:

        try:

            fcntl.flock(
                lock,
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )

        except BlockingIOError:

            raise RuntimeError(
                "Another batch process is running"
            )

        with FinancialLLMJudgeV2() as judge:

            identity = build_run_identity(
                records,
                judge,
            )

            with JudgmentCheckpointStore(
                RUN_DIR / "checkpoint.sqlite3"
            ) as store:

                store.validate_run_identity(
                    identity
                )

                completed = store.completed_keys()

                failure_counts = (
                    load_failure_counts(store)
                )

                known_keys = (
                    completed
                    | set(failure_counts)
                )

                if not known_keys.issubset(
                    lookup.keys()
                ):

                    raise ValueError(
                        "Unexpected checkpoint records"
                    )

                for payload in store.load_judgments():

                    validate_checkpoint(
                        payload,
                        lookup[record_key(payload)],
                        identity,
                    )

                schedule = build_schedule(
                    records=records,
                    completed_keys=completed,
                    failure_counts=failure_counts,
                    max_failures=max_failures,
                    include_retries=include_retries,
                )

                print(
                    "Scheduler version:",
                    SCHEDULER_VERSION,
                )

                print(
                    json.dumps(
                        summarize_schedule(schedule),
                        indent=2,
                    )
                )

                if dry_run:

                    print(
                        "\nDry run complete. "
                        "No LLM inference performed."
                    )

                    return None

                scheduled = schedule["scheduled"]

                if limit is not None:

                    scheduled = scheduled[:limit]

                try:

                    for record in scheduled:

                        key = record_key(record)

                        verify_model(judge)

                        session_attempted += 1

                        try:

                            result = judge.judge(record)

                            payload = result.model_dump()

                            validate_checkpoint(
                                payload,
                                record,
                                identity,
                            )

                        except Exception as error:

                            store.save_failure(
                                key[0],
                                key[1],
                                error,
                            )

                            print(
                                "DEFERRED:",
                                key[0],
                                key[1][:12],
                                "|",
                                str(error),
                                flush=True,
                            )

                            continue

                        verify_model(judge)

                        store.save_judgment(payload)

                        completed.add(key)

                        session_completed += 1

                        print(
                            f"[{len(completed)}/{len(records)}]",
                            result.query_id,
                            "| Grade:", result.relevance,
                            "|", result.grounding_method,
                            "|",
                            round(
                                result.latency_ms / 1000,
                                3,
                            ),
                            "s",
                            flush=True,
                        )

                        if session_attempted % 25 == 0:

                            export_artifacts(
                                store,
                                records,
                                identity,
                                time.perf_counter() - start,
                                session_completed,
                            )

                            save_scheduler_artifacts(
                                store,
                                records,
                                max_failures,
                                include_retries,
                                session_attempted,
                                session_completed,
                            )

                except KeyboardInterrupt:

                    print(
                        "\nInterrupted. "
                        "Checkpoints preserved."
                    )

                    raise

                finally:

                    export_artifacts(
                        store,
                        records,
                        identity,
                        time.perf_counter() - start,
                        session_completed,
                    )

                    report = save_scheduler_artifacts(
                        store,
                        records,
                        max_failures,
                        include_retries,
                        session_attempted,
                        session_completed,
                    )

                print("\nSCHEDULER SUMMARY")

                print(
                    json.dumps(
                        report,
                        indent=2,
                    )
                )

                return report


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--include-retries",
        action="store_true",
    )

    parser.add_argument(
        "--max-failures",
        type=int,
        default=DEFAULT_MAX_FAILURES,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:

        parser.error(
            "--limit must be positive"
        )

    if args.max_failures < 1:

        parser.error(
            "--max-failures must be positive"
        )

    report = run_batch(
        limit=args.limit,
        include_retries=args.include_retries,
        max_failures=args.max_failures,
        dry_run=args.dry_run,
    )

    if (
        report is not None
        and args.limit is None
        and report["remaining"] > 0
    ):

        print(
            "\nProcessing pass finished with "
            "unresolved records."
        )

        raise SystemExit(2)


if __name__ == "__main__":

    main()
