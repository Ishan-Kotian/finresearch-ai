import json
import hashlib

from pathlib import Path


ROOT = Path("data/evaluation/reports")


def prediction_key(question, claim, evidence):

    payload = json.dumps(
        [question, claim, evidence],
        ensure_ascii=False,
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def insert_unique(registry, key, value):

    if key in registry and registry[key] != value:

        raise ValueError(
            "Conflicting predictions for identical evidence"
        )

    registry[key] = value


def load_prediction_registry():

    normalization = json.loads(
        (
            ROOT / "nli_normalization_benchmark.json"
        ).read_text()
    )

    windows = json.loads(
        (
            ROOT / "window_nli_benchmark.json"
        ).read_text()
    )

    registry = {
        "raw_nli": {},
        "normalized_nli": {},
        "window_nli": {},
    }

    for record in normalization["records"]:

        key = prediction_key(
            record["question"],
            record["claim"],
            record["evidence"],
        )

        for method, field in [
            ("raw_nli", "raw"),
            ("normalized_nli", "normalized"),
        ]:

            prediction = record[field]

            insert_unique(
                registry[method],
                key,
                {
                    "entailment":
                        prediction["entailment"],
                    "contradiction":
                        prediction["contradiction"],
                    "truncated":
                        prediction["truncated"],
                },
            )

    for record in windows["records"]:

        result = record["result"]

        key = prediction_key(
            record["question"],
            result["claim"],
            record["evidence_text"],
        )

        insert_unique(
            registry["window_nli"],
            key,
            {
                "supported":
                    result["status"] == "supported",
                "status": result["status"],
            },
        )

    return registry


def match_predictions(examples, registry):

    matched = []

    for example in examples:

        key = prediction_key(
            example["question"],
            example["claim"],
            example["evidence_text"],
        )

        predictions = {}

        for method, entries in registry.items():

            if key not in entries:

                raise ValueError(
                    f"Missing prediction: {method} "
                    f"for {example['example_id']}"
                )

            predictions[method] = entries[key]

        matched.append({
            **example,
            "predictions": predictions,
        })

    return matched
