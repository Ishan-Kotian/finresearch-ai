import argparse
import hashlib
import json
import time

from datetime import datetime, timezone
from pathlib import Path

from llm.ollama_client import OllamaClient
from llm.schemas import LLMMessage

from evaluation.ai_annotation_schemas import (
    AIAnnotation,
)

from prompts.financial_annotation import (
    FINANCIAL_ANNOTATION_SYSTEM_PROMPT,
    ANNOTATION_PROMPT_VERSION,
)


ROOT = Path(
    "data/evaluation/verification_annotations"
)

INPUT = ROOT / "verification_dataset.jsonl"

OUTPUT = ROOT / "ai_annotations.jsonl"

ERRORS = ROOT / "ai_annotation_errors.jsonl"

MODEL = "qwen3:8b"


def utc_now():

    return datetime.now(timezone.utc).isoformat()


def input_hash(example):

    payload = json.dumps(
        {
            "claim": example["claim"],
            "evidence": example["evidence_text"],
            "ticker": example["ticker"],
            "source_url": example["source_url"],
        },
        ensure_ascii=False,
        sort_keys=True,
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def load_jsonl(path):

    if not path.exists():
        return []

    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def append_jsonl(path, record):

    with path.open("a", encoding="utf-8") as file:

        file.write(
            json.dumps(
                record,
                ensure_ascii=False,
            ) + "\n"
        )

        file.flush()


def validate_annotation(annotation, evidence):

    quote = annotation.evidence_quote

    if quote and quote not in evidence:

        raise ValueError(
            "Evidence quotation is not an exact substring"
        )

    if annotation.label.value in {
        "supported",
        "contradicted",
    } and not quote.strip():

        raise ValueError(
            "Supported or contradicted label requires evidence"
        )


def annotate_example(client, example):

    started = time.perf_counter()

    payload = {
        "company": example["ticker"],
        "claim": example["claim"],
        "evidence": example["evidence_text"],
    }

    messages = [

        LLMMessage(
            role="system",
            content=FINANCIAL_ANNOTATION_SYSTEM_PROMPT,
        ),

        LLMMessage(
            role="user",
            content=json.dumps(
                payload,
                ensure_ascii=False,
            ),
        ),
    ]

    annotation, response = client.structured_chat(
        messages=messages,
        schema=AIAnnotation,
        temperature=0,
        max_tokens=512,
    )

    validate_annotation(
        annotation,
        example["evidence_text"],
    )

    return {

        "example_id": example["example_id"],

        "split": example["split"],

        "input_sha256": input_hash(example),

        "ai_label": annotation.label.value,

        "ai_reason": annotation.reason,

        "ai_evidence_quote":
            annotation.evidence_quote,

        "ai_confidence":
            annotation.confidence,

        "annotation_type":
            "provisional_ai",

        "model": response.model,

        "prompt_version":
            ANNOTATION_PROMPT_VERSION,

        "prompt_tokens":
            response.prompt_tokens,

        "completion_tokens":
            response.completion_tokens,

        "latency_ms": (
            time.perf_counter() - started
        ) * 1000,

        "created_at": utc_now(),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["development", "test"],
        default="development",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    examples = [
        row for row in load_jsonl(INPUT)
        if row["split"] == args.split
    ]

    if not examples:
        raise ValueError("No annotation examples found")

    completed = {}

    for row in load_jsonl(OUTPUT):

        eid = row["example_id"]

        if eid in completed:
            raise ValueError(
                f"Duplicate checkpoint: {eid}"
            )

        completed[eid] = row

    pending = []

    for example in examples:

        eid = example["example_id"]

        if eid in completed:

            existing = completed[eid]

            if existing["input_sha256"] != input_hash(example):
                raise ValueError(
                    f"Checkpoint input changed: {eid}"
                )

            if existing["prompt_version"] != ANNOTATION_PROMPT_VERSION:
                raise ValueError(
                    f"Checkpoint prompt changed: {eid}"
                )

            continue

        pending.append(example)

    if args.limit is not None:

        pending = pending[:args.limit]

    print("\nAI FINANCIAL ANNOTATION")

    print("Split:", args.split)

    print("Total examples:", len(examples))

    print(
        "Already completed:",
        sum(
            row["example_id"] in completed
            for row in examples
        ),
    )

    print("Pending this run:", len(pending))

    success = 0
    failed = 0

    started = time.perf_counter()

    with OllamaClient(
        model=MODEL,
        timeout=180,
        max_retries=2,
        context_length=4096,
    ) as client:

        for index, example in enumerate(
            pending,
            start=1,
        ):

            eid = example["example_id"]

            try:

                record = annotate_example(
                    client,
                    example,
                )

                append_jsonl(OUTPUT, record)

                success += 1

                print(
                    f"[{index}/{len(pending)}]",
                    eid,
                    record["ai_label"],
                    f"{record['latency_ms'] / 1000:.2f}s",
                    flush=True,
                )

            except Exception as error:

                failed += 1

                append_jsonl(ERRORS, {

                    "example_id": eid,

                    "error": str(error),

                    "created_at": utc_now(),
                })

                print(
                    f"[{index}/{len(pending)}] FAILED:",
                    eid,
                    str(error),
                    flush=True,
                )

    print("\nANNOTATION RUN SUMMARY")

    print("Successful:", success)

    print("Failed:", failed)

    print(
        "Elapsed seconds:",
        round(time.perf_counter() - started, 2),
    )

    print("Output:", OUTPUT)


if __name__ == "__main__":

    main()
