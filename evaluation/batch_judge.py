import argparse
import hashlib
import json
import os
import time

from datetime import datetime, timezone

import pandas as pd

from config.settings import (
    EVALUATION_DIR,
    EVALUATION_POOL_PATH,
    EVALUATION_MANIFEST_PATH,
)

from evaluation.llm_judge import (
    FinancialLLMJudge,
    FinancialJudgmentResult,
    validate_judgment,
)

from llm.schemas import RelevanceJudgment

from prompts.relevance_judge import (
    SYSTEM_PROMPT,
    PROMPT_VERSION,
    build_judge_messages,
)


OUTPUT_DIR = EVALUATION_DIR / "ai_judgments"

RANDOM_SEED = 42

COMPANIES = [
    "AAPL",
    "AMD",
    "GOOGL",
    "MSFT",
    "NVDA",
]


def calculate_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def hash_text(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def record_key(record):

    return (
        record["query_id"],
        record["chunk_id"],
    )


def load_candidate_pool():

    manifest = json.loads(
        EVALUATION_MANIFEST_PATH.read_text()
    )

    expected_hash = manifest[
        "artifacts"
    ]["pool_sha256"]

    actual_hash = calculate_hash(
        EVALUATION_POOL_PATH
    )

    if actual_hash != expected_hash:

        raise ValueError(
            "Candidate pool checksum mismatch"
        )

    pool = pd.read_parquet(
        EVALUATION_POOL_PATH
    )

    required = {
        "query_id",
        "chunk_id",
        "query",
        "text",
        "ticker",
        "split",
        "form",
        "filing_date",
        "section_name",
        "source_url",
    }

    missing = required - set(pool.columns)

    if missing:

        raise ValueError(
            f"Missing columns: {missing}"
        )

    if pool.duplicated(
        ["query_id", "chunk_id"]
    ).any():

        raise ValueError(
            "Duplicate evidence records"
        )

    if pool[list(required)].isna().any().any():

        raise ValueError(
            "Missing required evidence values"
        )

    return pool


def select_records(pool, mode):

    development = pool[
        pool["split"] == "development"
    ].copy()

    development = development.sort_values(
        ["query_id", "chunk_id"]
    ).reset_index(drop=True)

    if mode == "development":

        return development

    if mode != "pilot":

        raise ValueError(
            f"Unsupported mode: {mode}"
        )

    samples = []

    for ticker in COMPANIES:

        company = development[
            development["ticker"] == ticker
        ]

        if len(company) < 4:

            raise ValueError(
                f"Insufficient evidence for {ticker}"
            )

        samples.append(
            company.sample(
                n=4,
                random_state=RANDOM_SEED,
            )
        )

    return pd.concat(
        samples,
        ignore_index=True,
    ).sample(
        frac=1,
        random_state=RANDOM_SEED,
    ).reset_index(drop=True)


def append_jsonl(path, record):

    with open(
        path,
        "a",
        encoding="utf-8",
    ) as file:

        file.write(
            json.dumps(
                record,
                ensure_ascii=False,
            ) + "\n"
        )

        file.flush()

        os.fsync(file.fileno())


def write_json(path, data):

    temporary = path.with_suffix(
        ".tmp"
    )

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    os.replace(temporary, path)


def load_completed(path):

    completed = {}

    if not path.exists():

        return completed

    with open(
        path,
        encoding="utf-8",
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1,
        ):

            if not line.strip():

                continue

            try:

                record = json.loads(line)

                FinancialJudgmentResult.model_validate(
                    record
                )

            except Exception as error:

                raise ValueError(
                    f"Invalid checkpoint line "
                    f"{line_number}: {error}"
                ) from error

            key = record_key(record)

            if key in completed:

                raise ValueError(
                    f"Duplicate checkpoint: {key}"
                )

            completed[key] = record

    return completed


def build_run_identity(
    records,
    mode,
    model_info,
):

    keys = [
        list(record_key(record))
        for record in records
    ]

    input_hashes = []

    for record in records:

        messages = build_judge_messages(
            question=record["query"],
            passage=record["text"],
            ticker=record["ticker"],
            form=record["form"],
            filing_date=str(record["filing_date"]),
            section_name=record["section_name"],
            expected_evidence=record.get(
                "expected_evidence"
            ),
        )

        input_hashes.append(
            hash_text(
                json.dumps(
                    messages,
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        )

    digest = model_info.get("digest")

    if not digest:

        raise ValueError(
            "Model digest unavailable"
        )

    return {
        "mode": mode,
        "model": model_info.get("name"),
        "model_digest": digest,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": hash_text(
            SYSTEM_PROMPT
        ),
        "pool_sha256": calculate_hash(
            EVALUATION_POOL_PATH
        ),
        "selected_records_sha256": hash_text(
            json.dumps(keys)
        ),
        "input_messages_sha256": hash_text(
            json.dumps(input_hashes)
        ),
        "total_records": len(records),
        "random_seed": RANDOM_SEED,
        "temperature": 0.0,
        "max_output_tokens": 512,
    }


def validate_run_manifest(path, identity):

    if path.exists():

        existing = json.loads(
            path.read_text()
        )

        if existing != identity:

            raise ValueError(
                "Run configuration changed. "
                "Do not mix incompatible judgments."
            )

    else:

        write_json(path, identity)


def validate_completed(
    completed,
    records,
    identity,
):

    lookup = {
        record_key(record): record
        for record in records
    }

    for key, result in completed.items():

        if key not in lookup:

            raise ValueError(
                f"Unexpected checkpoint: {key}"
            )

        source = lookup[key]

        if (
            result["model_digest"]
            != identity["model_digest"]
        ):

            raise ValueError(
                "Checkpoint model digest mismatch"
            )

        if (
            result["prompt_sha256"]
            != identity["prompt_sha256"]
        ):

            raise ValueError(
                "Checkpoint prompt mismatch"
            )

        judgment = RelevanceJudgment(
            relevance=result["relevance"],
            explanation=result["explanation"],
            evidence_quote=result["evidence_quote"],
        )

        validate_judgment(
            judgment,
            source["text"],
        )


def summarize(completed, total):

    rows = list(completed.values())

    distribution = {
        str(grade): 0
        for grade in range(4)
    }

    for record in rows:

        distribution[
            str(record["relevance"])
        ] += 1

    latency = [
        row["latency_ms"]
        for row in rows
    ]

    return {
        "total_records": total,
        "completed": len(rows),
        "remaining": total - len(rows),
        "completion_percentage": round(
            len(rows) / total * 100, 2
        ) if total else 0,
        "relevance_distribution": distribution,
        "mean_latency_ms": round(
            sum(latency) / len(latency), 3
        ) if latency else None,
        "total_prompt_tokens": sum(
            row["prompt_tokens"]
            for row in rows
        ),
        "total_completion_tokens": sum(
            row["completion_tokens"]
            for row in rows
        ),
        "updated_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }


def run_batch(mode):

    pool = load_candidate_pool()

    selected = select_records(
        pool,
        mode,
    )

    records = selected.to_dict(
        orient="records"
    )

    run_dir = OUTPUT_DIR / mode

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        run_dir / "judgments.jsonl"
    )

    failure_path = (
        run_dir / "failures.jsonl"
    )

    manifest_path = (
        run_dir / "manifest.json"
    )

    summary_path = (
        run_dir / "summary.json"
    )

    lock_path = (
        run_dir / ".run.lock"
    )

    try:

        lock_fd = os.open(
            lock_path,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
        )

    except FileExistsError:

        raise RuntimeError(
            "Another run may be active. "
            "Check before removing the lock."
        )

    judge = None

    try:

        os.write(
            lock_fd,
            str(os.getpid()).encode(),
        )

        judge = FinancialLLMJudge()

        model_info = (
            judge.client.get_model_info()
        )

        identity = build_run_identity(
            records,
            mode,
            model_info,
        )

        if (
            output_path.exists()
            and not manifest_path.exists()
        ):

            raise ValueError(
                "Checkpoint exists without manifest"
            )

        validate_run_manifest(
            manifest_path,
            identity,
        )

        completed = load_completed(
            output_path
        )

        validate_completed(
            completed,
            records,
            identity,
        )

        print("=" * 60)
        print("FINRESEARCH AI — BATCH JUDGE")
        print("=" * 60)

        print("Mode:", mode)
        print("Total records:", len(records))
        print("Already completed:", len(completed))
        print("Model:", identity["model"])
        print("Prompt version:", PROMPT_VERSION)

        start = time.perf_counter()

        for record in records:

            key = record_key(record)

            if key in completed:

                continue

            try:

                result = judge.judge(record)

                payload = result.model_dump()

                payload["model_digest"] = (
                    identity["model_digest"]
                )

                append_jsonl(
                    output_path,
                    payload,
                )

                completed[key] = payload

                print(
                    f"[{len(completed)}/{len(records)}] "
                    f"{result.query_id} | "
                    f"Grade: {result.relevance} | "
                    f"{result.latency_ms / 1000:.2f}s",
                    flush=True,
                )

            except Exception as error:

                append_jsonl(
                    failure_path,
                    {
                        "query_id": record["query_id"],
                        "chunk_id": record["chunk_id"],
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "timestamp": datetime.now(
                            timezone.utc
                        ).isoformat(),
                    },
                )

                print(
                    f"FAILED: {record['query_id']} | "
                    f"{error}",
                    flush=True,
                )

                if isinstance(error, OSError):

                    raise

            write_json(
                summary_path,
                summarize(
                    completed,
                    len(records),
                ),
            )

        report = summarize(
            completed,
            len(records),
        )

        report["session_seconds"] = round(
            time.perf_counter() - start,
            3,
        )

        write_json(
            summary_path,
            report,
        )

        print("\nBATCH SUMMARY")

        print(
            json.dumps(
                report,
                indent=2,
            )
        )

        print("\nOutput:", output_path)

        if report["remaining"]:

            print(
                "Incomplete run. "
                "Execute the same command to resume."
            )

    finally:

        if judge is not None:

            judge.close()

        os.close(lock_fd)

        lock_path.unlink(
            missing_ok=True
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["pilot", "development"],
        default="pilot",
    )

    args = parser.parse_args()

    run_batch(args.mode)


if __name__ == "__main__":

    main()
