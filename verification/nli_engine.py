import logging
import time

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

from config.settings import (
    NLI_MODEL_NAME,
    NLI_DEVICE,
    NLI_BATCH_SIZE,
    NLI_MAX_LENGTH,
)

from verification.schemas import (
    NLILabel,
    NLIPrediction,
)


logger = logging.getLogger(__name__)


def detect_device():

    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def resolve_label_mapping(id2label):

    mapping = {}

    for index, label in id2label.items():

        normalized = str(label).strip().lower()

        if normalized in {
            "entailment",
            "neutral",
            "contradiction",
        }:

            mapping[normalized] = int(index)

    required = {
        "entailment",
        "neutral",
        "contradiction",
    }

    if set(mapping) != required:

        raise ValueError(
            f"Unsupported NLI labels: {id2label}"
        )

    if set(mapping.values()) != {0, 1, 2}:

        raise ValueError(
            "Invalid NLI label indices"
        )

    return mapping


def validate_pairs(pairs):

    for premise, hypothesis in pairs:

        if not isinstance(premise, str):

            raise TypeError(
                "Premise must be a string"
            )

        if not isinstance(hypothesis, str):

            raise TypeError(
                "Hypothesis must be a string"
            )

        if not premise.strip():

            raise ValueError(
                "Premise cannot be empty"
            )

        if not hypothesis.strip():

            raise ValueError(
                "Hypothesis cannot be empty"
            )


class FinancialNLIEngine:

    def __init__(
        self,
        model_name=NLI_MODEL_NAME,
        device=NLI_DEVICE,
        batch_size=NLI_BATCH_SIZE,
        max_length=NLI_MAX_LENGTH,
    ):

        if batch_size < 1:

            raise ValueError(
                "Batch size must be positive"
            )

        if max_length < 16:

            raise ValueError(
                "Maximum length is too small"
            )

        self.model_name = model_name

        self.device = (
            detect_device()
            if device == "auto"
            else device
        )

        self.batch_size = batch_size

        self.max_length = max_length

        started = time.perf_counter()

        logger.info(
            "Loading NLI model: %s",
            model_name,
        )

        self.tokenizer = (
            AutoTokenizer.from_pretrained(
                model_name
            )
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(model_name)
        )

        self.label_mapping = (
            resolve_label_mapping(
                self.model.config.id2label
            )
        )

        self.model.to(self.device)

        self.model.eval()

        self.load_seconds = (
            time.perf_counter() - started
        )

        logger.info(
            "NLI model loaded on %s in %.2f seconds",
            self.device,
            self.load_seconds,
        )

    def predict(self, pairs):

        pairs = list(pairs)

        validate_pairs(pairs)

        if not pairs:

            return []

        predictions = []

        for start in range(
            0,
            len(pairs),
            self.batch_size,
        ):

            batch = pairs[
                start:start + self.batch_size
            ]

            premises = [
                pair[0] for pair in batch
            ]

            hypotheses = [
                pair[1] for pair in batch
            ]

            lengths = self.tokenizer(
                premises,
                hypotheses,
                truncation=False,
                padding=False,
                verbose=False,
            )["input_ids"]

            truncated = [
                len(ids) > self.max_length
                for ids in lengths
            ]

            inputs = self.tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )

            inputs = {
                key: value.to(self.device)
                for key, value in inputs.items()
            }

            with torch.inference_mode():

                logits = self.model(
                    **inputs
                ).logits

                probabilities = torch.softmax(
                    logits.float(),
                    dim=-1,
                ).cpu().tolist()

            for scores, was_truncated in zip(
                probabilities,
                truncated,
            ):

                mapped = {
                    label: scores[index]
                    for label, index
                    in self.label_mapping.items()
                }

                label = max(
                    mapped,
                    key=mapped.get,
                )

                predictions.append(
                    NLIPrediction(
                        label=NLILabel(label),
                        entailment=mapped[
                            "entailment"
                        ],
                        neutral=mapped[
                            "neutral"
                        ],
                        contradiction=mapped[
                            "contradiction"
                        ],
                        truncated=was_truncated,
                    )
                )

        return predictions

    def get_model_info(self):

        return {
            "model_name": self.model_name,
            "device": self.device,
            "batch_size": self.batch_size,
            "max_length": self.max_length,
            "label_mapping": self.label_mapping,
            "load_seconds": self.load_seconds,
            "parameters": sum(
                parameter.numel()
                for parameter
                in self.model.parameters()
            ),
        }
