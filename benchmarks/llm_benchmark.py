
import json
import time
import statistics
from datetime import datetime, timezone

import numpy as np
import requests

from config.settings import DATA_DIR


BASE_URL = "http://127.0.0.1:11434"
MODEL = "qwen3:8b"

CONTEXT_LENGTH = 4096
MAX_OUTPUT_TOKENS = 256
REPETITIONS = 3

OUTPUT_PATH = (
    DATA_DIR / "evaluation" / "llm_benchmark.json"
)

QUESTIONS = [
    "Explain the difference between SEC 10-K and 10-Q filings.",
    "How is gross profit margin calculated?",
    "What is free cash flow and how is it calculated?",
    "Explain the difference between revenue and net income.",
    "What is customer concentration risk?"
]


def unload_model():

    response = requests.post(
        f"{BASE_URL}/api/generate",
        json={
            "model": MODEL,
            "keep_alive": 0,
        },
        timeout=60,
    )

    response.raise_for_status()

    print("Model unload requested.")


def verify_model_unloaded():

    response = requests.get(
        f"{BASE_URL}/api/ps",
        timeout=10,
    )

    response.raise_for_status()

    models = response.json().get("models", [])

    return not any(
        model.get("name") == MODEL
        or model.get("model") == MODEL
        for model in models
    )


def run_inference(question, request_type):

    payload = {
        "model": MODEL,

        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a financial research assistant. "
                    "Provide accurate and concise answers "
                    "in under 100 words."
                ),
            },
            {
                "role": "user",
                "content": question,
            },
        ],

        "stream": False,
        "think": False,
        "keep_alive": "5m",

        "options": {
            "temperature": 0,
            "seed": 42,
            "num_ctx": CONTEXT_LENGTH,
            "num_predict": MAX_OUTPUT_TOKENS,
        },
    }

    start = time.perf_counter()

    response = requests.post(
        f"{BASE_URL}/api/chat",
        json=payload,
        timeout=180,
    )

    response.raise_for_status()

    data = response.json()

    elapsed = time.perf_counter() - start

    if not data.get("done"):
        raise RuntimeError("Incomplete model response")

    message = data.get("message", {})

    answer = message.get("content", "")

    if not answer.strip():
        raise RuntimeError("Empty model response")

    prompt_tokens = data.get("prompt_eval_count", 0)

    completion_tokens = data.get("eval_count", 0)

    load_seconds = (
        data.get("load_duration", 0) / 1e9
    )

    prompt_seconds = (
        data.get("prompt_eval_duration", 0) / 1e9
    )

    generation_seconds = (
        data.get("eval_duration", 0) / 1e9
    )

    return {
        "request_type": request_type,

        "question": question,

        "answer": answer,

        "latency_seconds": round(elapsed, 4),

        "load_seconds": round(load_seconds, 4),

        "prompt_seconds": round(prompt_seconds, 4),

        "generation_seconds": round(
            generation_seconds, 4
        ),

        "prompt_tokens": prompt_tokens,

        "completion_tokens": completion_tokens,

        "prompt_tokens_per_second": round(
            prompt_tokens / prompt_seconds
            if prompt_seconds > 0 else 0,
            3,
        ),

        "generation_tokens_per_second": round(
            completion_tokens / generation_seconds
            if generation_seconds > 0 else 0,
            3,
        ),

        "thinking_present": bool(
            message.get("thinking", "").strip()
        ),

        "done_reason": data.get("done_reason"),
    }


def summarize(results):

    latencies = [
        result["latency_seconds"]
        for result in results
    ]

    return {
        "total_requests": len(results),

        "mean_latency_seconds": round(
            statistics.mean(latencies), 3
        ),

        "p50_latency_seconds": round(
            float(np.percentile(latencies, 50)), 3
        ),

        "p95_latency_seconds": round(
            float(np.percentile(latencies, 95)), 3
        ),

        "p99_latency_seconds": round(
            float(np.percentile(latencies, 99)), 3
        ),

        "max_latency_seconds": round(
            max(latencies), 3
        ),

        "mean_load_seconds": round(
            statistics.mean(
                r["load_seconds"]
                for r in results
            ), 3
        ),

        "mean_generation_tokens_per_second": round(
            statistics.mean(
                r["generation_tokens_per_second"]
                for r in results
            ), 3
        ),

        "mean_prompt_tokens_per_second": round(
            statistics.mean(
                r["prompt_tokens_per_second"]
                for r in results
            ), 3
        ),

        "total_generated_tokens": sum(
            r["completion_tokens"]
            for r in results
        ),

        "truncated_responses": sum(
            r["done_reason"] == "length"
            for r in results
        ),

        "thinking_responses": sum(
            r["thinking_present"]
            for r in results
        ),
    }


def main():

    print("=" * 70)
    print("FINRESEARCH AI — LOCAL LLM BENCHMARK")
    print("=" * 70)

    version_response = requests.get(
        f"{BASE_URL}/api/version",
        timeout=10,
    )

    version_response.raise_for_status()

    ollama_version = version_response.json()

    print("\nOllama:", ollama_version)
    print("Model:", MODEL)
    print("Context:", CONTEXT_LENGTH)
    print("Thinking: Disabled")
    print("Repetitions:", REPETITIONS)

    print("\nUNLOADING MODEL")

    unload_model()

    time.sleep(2)

    if not verify_model_unloaded():

        raise RuntimeError(
            "Model is still loaded. "
            "Cannot measure controlled cold start."
        )

    print("\nCOLD START BENCHMARK")

    cold_result = run_inference(
        QUESTIONS[0],
        request_type="cold",
    )

    print(json.dumps(
        cold_result,
        indent=2,
    ))

    print("\nWARM INFERENCE BENCHMARK")

    warm_results = []

    total_requests = (
        len(QUESTIONS) * REPETITIONS
    )

    start = time.perf_counter()

    for repetition in range(REPETITIONS):

        for question in QUESTIONS:

            result = run_inference(
                question,
                request_type="warm",
            )

            result["repetition"] = repetition + 1

            warm_results.append(result)

            print(
                f"[{len(warm_results)}/{total_requests}] "
                f"Latency: {result['latency_seconds']:.3f}s | "
                f"Generation: "
                f"{result['generation_tokens_per_second']:.2f} tok/s"
            )

    elapsed = time.perf_counter() - start

    warm_summary = summarize(warm_results)

    report = {
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "model": MODEL,

        "ollama_version": ollama_version,

        "context_length": CONTEXT_LENGTH,

        "max_output_tokens": MAX_OUTPUT_TOKENS,

        "thinking": False,

        "unique_questions": len(QUESTIONS),

        "repetitions": REPETITIONS,

        "cold_start": cold_result,

        "warm_summary": warm_summary,

        "warm_total_seconds": round(elapsed, 3),

        "warm_requests_per_second": round(
            len(warm_results) / elapsed, 3
        ),

        "warm_results": warm_results,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY")
    print("=" * 70)

    print("\nCOLD START")

    print(json.dumps({
        key: value
        for key, value in cold_result.items()
        if key != "answer"
    }, indent=2))

    print("\nWARM INFERENCE")

    print(json.dumps(
        warm_summary,
        indent=2,
    ))

    print(
        f"\nTotal warm benchmark time: "
        f"{elapsed:.3f}s"
    )

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
