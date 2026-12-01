import argparse
import fcntl
import json
import time

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config.settings import BASE_DIR

from evaluation.batch_judge import (
    calculate_hash,
    write_json,
)

from evaluation.checkpoint_store import (
    JudgmentCheckpointStore,
)

from evaluation.llm_judge_v3 import (
    FinancialLLMJudgeV3,
    FinancialJudgmentV3,
    JUDGE_VERSION,
    hash_text,
    hash_messages,
)

from evaluation.evidence_spans import (
    SPAN_VERSION,
    build_evidence_spans,
    resolve_evidence_ids,
)

from llm.judge_v3_schemas import (
    RelevanceJudgmentV3,
)

from prompts.relevance_judge_v3 import (
    PROMPT_VERSION,
    build_judge_v3_messages,
)

from benchmarks.judge_v3_benchmark import (
    load_recovery_records,
    QUEUE_PATH,
)


RUN_DIR = (
    QUEUE_PATH.parent.parent
    / "development_v3"
    / "recovery"
)

V2_DIR = QUEUE_PATH.parent


def record_key(record):

    return (
        record["query_id"],
        record["chunk_id"],
    )


def canonical_json(value):

    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def build_identity(records, judge):

    source_files = [
        "evaluation/recover_judge_v3.py",
        "evaluation/llm_judge_v3.py",
        "evaluation/evidence_spans.py",
        "evaluation/checkpoint_store.py",
        "llm/judge_v3_schemas.py",
        "llm/ollama_client.py",
        "llm/schemas.py",
        "prompts/relevance_judge_v3.py",
        "benchmarks/judge_v3_benchmark.py",
        "evaluation/batch_judge.py",
        "config/settings.py",
    ]

    inputs = []

    for record in records:

        spans = build_evidence_spans(
            record["text"]
        )

        messages = build_judge_v3_messages(
            record,
            spans,
        )

        inputs.append({
            "query_id": record["query_id"],
            "chunk_id": record["chunk_id"],
            "input_sha256": hash_messages(
                messages
            ),
            "source_url": record["source_url"],
        })

    return {
        "scope": "development_recovery",
        "judge_version": JUDGE_VERSION,
        "prompt_version": PROMPT_VERSION,
        "span_version": SPAN_VERSION,
        "model_digest": judge.model_digest,
        "ollama_version": (
            judge.client.health_check()
        ),
        "total_records": len(records),
        "queue_sha256": calculate_hash(
            QUEUE_PATH
        ),
        "v2_judgments_sha256": calculate_hash(
            V2_DIR / "judgments.parquet"
        ),
        "inputs_sha256": hash_text(
            canonical_json(inputs)
        ),
        "temperature": 0.0,
        "max_output_tokens": 512,
        "code_hashes": {
            name: calculate_hash(
                BASE_DIR / name
            )
            for name in source_files
        },
    }


def validate_result(
    payload,
    record,
    identity,
):

    result = FinancialJudgmentV3.model_validate(
        payload
    )

    expected = {
        "query_id": record["query_id"],
        "chunk_id": record["chunk_id"],
        "ticker": record["ticker"],
        "split": "development",
        "source_url": record["source_url"],
        "model_digest": identity["model_digest"],
        "judge_version": JUDGE_VERSION,
        "prompt_version": PROMPT_VERSION,
        "span_version": SPAN_VERSION,
        "passage_sha256": hash_text(
            record["text"]
        ),
    }

    for field, value in expected.items():

        if getattr(result, field) != value:

            raise ValueError(
                f"Provenance mismatch: {field}"
            )

    RelevanceJudgmentV3(
        relevance=result.relevance,
        explanation=result.explanation,
        evidence_ids=result.evidence_ids,
    )

    spans = build_evidence_spans(
        record["text"]
    )

    messages = build_judge_v3_messages(
        record,
        spans,
    )

    registry_hash = hash_text(
        canonical_json([
            span.model_dump()
            for span in spans
        ])
    )

    if result.registry_sha256 != registry_hash:

        raise ValueError(
            "Registry checksum mismatch"
        )

    if result.input_sha256 != hash_messages(
        messages
    ):

        raise ValueError(
            "Input checksum mismatch"
        )

    if result.prompt_sha256 != hash_text(
        messages[0]["content"]
    ):

        raise ValueError(
            "Prompt checksum mismatch"
        )

    if result.total_available_spans != len(spans):

        raise ValueError(
            "Span count mismatch"
        )

    selected = resolve_evidence_ids(
        record["text"],
        spans,
        result.evidence_ids,
    )

    if [
        span.model_dump()
        for span in selected
    ] != [
        span.model_dump()
        for span in result.evidence
    ]:

        raise ValueError(
            "Stored evidence mismatch"
        )

    return result


def export_results(
    store,
    records,
    identity,
    session_attempted,
    session_completed,
    elapsed,
):

    judgments = store.load_judgments()

    total = len(records)

    completed = len(judgments)

    summary = {
        "scope": "development_recovery",
        "judge_version": JUDGE_VERSION,
        "total_records": total,
        "completed": completed,
        "remaining": total - completed,
        "completion_percentage": (
            completed / total * 100
        ),
        "historical_failure_events": (
            store.count_failures()
        ),
        "session_attempted": session_attempted,
        "session_completed": session_completed,
        "session_seconds": elapsed,
        "label_source": "provisional_ai",
        "human_validated": False,
        "relevance_distribution": dict(
            Counter(
                str(row["relevance"])
                for row in judgments
            )
        ),
        "updated_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    if judgments:

        output = RUN_DIR / "judgments.jsonl"

        temporary = output.with_suffix(
            ".jsonl.tmp"
        )

        with temporary.open(
            "w",
            encoding="utf-8",
        ) as handle:

            for row in judgments:

                handle.write(
                    canonical_json(row) + "\n"
                )

        temporary.replace(output)

        summary["jsonl_sha256"] = (
            calculate_hash(output)
        )

        frame = pd.DataFrame(judgments)

        # Preserve nested evidence as JSON strings
        # for predictable Parquet serialization.

        for column in [
            "evidence",
            "evidence_ids",
        ]:

            frame[column] = frame[column].map(
                canonical_json
            )

        parquet_path = (
            RUN_DIR / "judgments.parquet"
        )

        temporary = parquet_path.with_suffix(
            ".parquet.tmp"
        )

        frame.to_parquet(
            temporary,
            index=False,
        )

        temporary.replace(parquet_path)

        summary["parquet_sha256"] = (
            calculate_hash(parquet_path)
        )

    write_json(
        RUN_DIR / "manifest.json",
        identity,
    )

    write_json(
        RUN_DIR / "summary.json",
        summary,
    )

    return summary


def run_recovery(limit=None, dry_run=False):

    RUN_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = load_recovery_records()

    if not records:

        raise ValueError(
            "Recovery queue is empty"
        )

    lookup = {
        record_key(record): record
        for record in records
    }

    if len(lookup) != len(records):

        raise ValueError(
            "Duplicate recovery records"
        )

    start = time.perf_counter()

    attempted = 0

    completed_now = 0

    with (RUN_DIR / ".run.lock").open("a") as lock:

        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

        with FinancialLLMJudgeV3() as judge:

            identity = build_identity(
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

                if not completed.issubset(
                    lookup.keys()
                ):

                    raise ValueError(
                        "Unexpected checkpoint keys"
                    )

                for payload in store.load_judgments():

                    validate_result(
                        payload,
                        lookup[record_key(payload)],
                        identity,
                    )

                failures = dict(
                    (
                        (query_id, chunk_id),
                        count,
                    )
                    for query_id, chunk_id, count
                    in store.connection.execute(
                        """
                        SELECT
                            query_id,
                            chunk_id,
                            COUNT(*)
                        FROM failures
                        GROUP BY query_id, chunk_id
                        """
                    ).fetchall()
                )

                # Fresh records first. Previously
                # failed records are deferred.

                pending = [
                    record
                    for record in records
                    if record_key(record)
                    not in completed
                    and failures.get(
                        record_key(record), 0
                    ) == 0
                ]

                print("=" * 60)
                print("FINRESEARCH AI — V3 RECOVERY")
                print("=" * 60)

                print("Total records:", len(records))
                print("Already completed:", len(completed))
                print("Fresh records:", len(pending))
                print(
                    "Deferred:",
                    len(records)
                    - len(completed)
                    - len(pending),
                )

                if dry_run:

                    print(
                        "Dry run complete. "
                        "No inference performed."
                    )

                    return None

                if limit is not None:

                    pending = pending[:limit]

                try:

                    for record in pending:

                        key = record_key(record)

                        judge.verify_model()

                        attempted += 1

                        try:

                            result = judge.judge(
                                record
                            )

                            payload = result.model_dump()

                            validate_result(
                                payload,
                                record,
                                identity,
                            )

                        except RuntimeError:

                            # Stop on model or service
                            # runtime errors rather than
                            # quarantining the whole queue.

                            raise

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
                                str(error),
                                flush=True,
                            )

                            continue

                        judge.verify_model()

                        store.save_judgment(
                            payload
                        )

                        completed.add(key)

                        completed_now += 1

                        print(
                            f"[{len(completed)}/{len(records)}]",
                            result.query_id,
                            "| Grade:", result.relevance,
                            "| Evidence:", result.evidence_ids,
                            "|",
                            round(
                                result.latency_ms / 1000,
                                3,
                            ),
                            "s",
                            flush=True,
                        )

                finally:

                    summary = export_results(
                        store,
                        records,
                        identity,
                        attempted,
                        completed_now,
                        time.perf_counter() - start,
                    )

                print("\nRECOVERY SUMMARY")

                print(
                    json.dumps(
                        summary,
                        indent=2,
                    )
                )

                return summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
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

    report = run_recovery(
        limit=args.limit,
        dry_run=args.dry_run,
    )

    if (
        report is not None
        and args.limit is None
        and report["remaining"] > 0
    ):

        raise SystemExit(2)


if __name__ == "__main__":

    main()
