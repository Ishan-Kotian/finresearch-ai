import argparse
import fcntl
import hashlib
import json
import os
import time

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config import settings

from evaluation.batch_judge import (
    OUTPUT_DIR,
    load_candidate_pool,
    calculate_hash,
    write_json,
)

from evaluation.checkpoint_store import (
    JudgmentCheckpointStore,
)

from evaluation.llm_judge_v2 import (
    FinancialLLMJudgeV2,
    FinancialJudgmentV2,
    JUDGE_VERSION,
    hash_messages,
    hash_text,
)

from evaluation.safe_grounding import (
    SAFE_GROUNDING_VERSION,
    safe_ground_evidence_quote,
)

from evaluation.llm_judge import (
    validate_judgment,
)

from llm.schemas import RelevanceJudgment

from prompts.relevance_judge import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_judge_messages,
)


RUN_DIR = OUTPUT_DIR / "development_v2"


def record_key(record):

    return (
        record["query_id"],
        record["chunk_id"],
    )


def select_development_records():

    pool = load_candidate_pool()

    development = pool[
        pool["split"] == "development"
    ].copy()

    development = development.sort_values(
        ["query_id", "chunk_id"]
    )

    if development.empty:

        raise ValueError(
            "Development dataset is empty"
        )

    if development.duplicated(
        ["query_id", "chunk_id"]
    ).any():

        raise ValueError(
            "Duplicate development records"
        )

    return development.to_dict(
        orient="records"
    )


def record_messages(record):

    return build_judge_messages(
        question=record["query"],
        passage=record["text"],
        ticker=record["ticker"],
        form=record["form"],
        filing_date=str(
            record["filing_date"]
        ),
        section_name=record["section_name"],
        expected_evidence=record.get(
            "expected_evidence"
        ),
    )


def build_run_identity(records, judge):

    inputs = [
        {
            "query_id": row["query_id"],
            "chunk_id": row["chunk_id"],
            "input_sha256": hash_messages(
                record_messages(row)
            ),
            "source_url": row["source_url"],
        }
        for row in records
    ]

    input_hash = hashlib.sha256(
        json.dumps(
            inputs,
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    code_files = [
        "evaluation/batch_judge_v2.py",
        "evaluation/checkpoint_store.py",
        "evaluation/llm_judge_v2.py",
        "evaluation/safe_grounding.py",
        "evaluation/evidence_grounding.py",
        "evaluation/llm_judge.py",
        "prompts/relevance_judge.py",
        "llm/ollama_client.py",
        "llm/schemas.py",
    ]

    code_hashes = {
        name: calculate_hash(
            settings.BASE_DIR / name
        )
        for name in code_files
    }

    return {
        "scope": "development",
        "total_records": len(records),
        "judge_version": JUDGE_VERSION,
        "prompt_version": PROMPT_VERSION,
        "grounding_version": SAFE_GROUNDING_VERSION,
        "prompt_sha256": hash_text(SYSTEM_PROMPT),
        "model": judge.model_info.get("name"),
        "model_digest": judge.model_digest,
        "pool_sha256": calculate_hash(
            settings.EVALUATION_POOL_PATH
        ),
        "input_sha256": input_hash,
        "temperature": 0.0,
        "max_output_tokens": 512,
        "context_length": judge.client.context_length,
        "seed": settings.LLM_SEED,
        "think": False,
        "ollama_version": judge.client.health_check(),
        "code_hashes": code_hashes,
    }


def verify_model(judge):

    current = judge.client.get_model_info()

    if current.get("digest") != judge.model_digest:

        raise RuntimeError(
            "Model digest changed during execution"
        )


def validate_checkpoint(
    payload,
    record,
    identity,
):

    result = FinancialJudgmentV2.model_validate(
        payload
    )

    expected = {
        "query_id": record["query_id"],
        "chunk_id": record["chunk_id"],
        "ticker": record["ticker"],
        "split": "development",
        "source_url": record["source_url"],
        "model": identity["model"],
        "model_digest": identity["model_digest"],
        "judge_version": identity["judge_version"],
        "prompt_version": identity["prompt_version"],
        "grounding_version": identity[
            "grounding_version"
        ],
        "prompt_sha256": identity["prompt_sha256"],
        "input_sha256": hash_messages(
            record_messages(record)
        ),
        "passage_sha256": hash_text(
            record["text"]
        ),
    }

    for field, value in expected.items():

        if getattr(result, field) != value:

            raise ValueError(
                f"Checkpoint mismatch: {field}"
            )

    judgment = RelevanceJudgment(
        relevance=result.relevance,
        explanation=result.explanation,
        evidence_quote=result.evidence_quote,
    )

    validate_judgment(
        judgment,
        record["text"],
    )

    grounded = safe_ground_evidence_quote(
        result.original_evidence_quote,
        record["text"],
    )

    if (
        grounded.grounded_quote
        != result.evidence_quote
        or grounded.start_offset
        != result.source_start_offset
        or grounded.end_offset
        != result.source_end_offset
        or grounded.method
        != result.grounding_method
        or grounded.corrected
        != result.grounding_corrected
    ):

        raise ValueError(
            "Checkpoint grounding mismatch"
        )

    return result


def export_artifacts(
    store,
    records,
    identity,
    elapsed,
    session_completed,
):

    judgments = store.load_judgments()

    completed = len(judgments)

    total = len(records)

    methods = Counter(
        row["grounding_method"]
        for row in judgments
    )

    grades = Counter(
        str(row["relevance"])
        for row in judgments
    )

    latencies = [
        row["latency_ms"]
        for row in judgments
    ]

    summary = {
        "scope": "development",
        "total_records": total,
        "completed": completed,
        "remaining": total - completed,
        "completion_percentage": (
            completed / total * 100
        ),
        "historical_failure_events": (
            store.count_failures()
        ),
        "grounding_methods": dict(methods),
        "relevance_distribution": dict(grades),
        "mean_latency_ms": (
            float(np.mean(latencies))
            if latencies else None
        ),
        "p95_latency_ms": (
            float(np.percentile(latencies, 95))
            if latencies else None
        ),
        "total_prompt_tokens": sum(
            row["prompt_tokens"]
            for row in judgments
        ),
        "total_completion_tokens": sum(
            row["completion_tokens"]
            for row in judgments
        ),
        "session_completed": session_completed,
        "session_seconds": elapsed,
        "updated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "label_source": "provisional_ai",
        "human_validated": False,
    }

    if judgments:

        parquet_path = (
            RUN_DIR / "judgments.parquet"
        )

        temporary = parquet_path.with_suffix(
            ".tmp"
        )

        pd.DataFrame(judgments).to_parquet(
            temporary,
            index=False,
        )

        os.replace(
            temporary,
            parquet_path,
        )

        jsonl_path = (
            RUN_DIR / "judgments.jsonl"
        )

        temporary = jsonl_path.with_suffix(
            ".tmp"
        )

        with temporary.open(
            "w",
            encoding="utf-8",
        ) as handle:

            for row in judgments:

                handle.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                    ) + "\n"
                )

        os.replace(
            temporary,
            jsonl_path,
        )

        summary["parquet_sha256"] = (
            calculate_hash(parquet_path)
        )

        summary["jsonl_sha256"] = (
            calculate_hash(jsonl_path)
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


def run_batch(limit=None):

    RUN_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = select_development_records()

    lookup = {
        record_key(row): row
        for row in records
    }

    session_completed = 0
    session_attempted = 0

    start = time.perf_counter()

    print("=" * 60)
    print("FINRESEARCH AI — DEVELOPMENT JUDGE V2")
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

                if not completed.issubset(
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

                print("Total records:", len(records))
                print("Already completed:", len(completed))
                print(
                    "Remaining:",
                    len(records) - len(completed),
                )

                try:

                    for record in records:

                        key = record_key(record)

                        if key in completed:
                            continue

                        if (
                            limit is not None
                            and session_attempted >= limit
                        ):
                            break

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
                                "FAILED:",
                                key[0],
                                str(error),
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

                        if session_completed % 25 == 0:

                            export_artifacts(
                                store,
                                records,
                                identity,
                                time.perf_counter() - start,
                                session_completed,
                            )

                except KeyboardInterrupt:

                    print(
                        "\nInterrupted. "
                        "Saved checkpoints are preserved."
                    )

                finally:

                    summary = export_artifacts(
                        store,
                        records,
                        identity,
                        time.perf_counter() - start,
                        session_completed,
                    )

                print("\nBATCH SUMMARY")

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
        help="Maximum new judgment attempts",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:

        parser.error(
            "--limit must be positive"
        )

    summary = run_batch(
        limit=args.limit
    )

    if (
        args.limit is None
        and summary["remaining"] > 0
    ):

        raise SystemExit(2)


if __name__ == "__main__":

    main()
