
import logging
import time

import numpy as np
import torch

from sentence_transformers import SentenceTransformer

from config.settings import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIMENSION,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MAX_LENGTH,
    EMBEDDING_DEVICE,
    NORMALIZE_EMBEDDINGS,
    QUERY_INSTRUCTION,
)


logger = logging.getLogger(__name__)


# ==========================================
# AUTOMATIC DEVICE DETECTION
# ==========================================

def detect_device() -> str:

    if torch.cuda.is_available():

        return "cuda"

    if torch.backends.mps.is_available():

        return "mps"

    return "cpu"


# ==========================================
# EMBEDDING ENGINE
# ==========================================

class FinancialEmbeddingEngine:

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        device: str = EMBEDDING_DEVICE,
        batch_size: int = EMBEDDING_BATCH_SIZE,
    ):

        self.model_name = model_name

        self.device = (
            detect_device()
            if device == "auto"
            else device
        )

        self.batch_size = batch_size

        logger.info(
            "Loading embedding model: %s",
            self.model_name
        )

        logger.info(
            "Inference device: %s",
            self.device
        )

        start_time = time.perf_counter()

        self.model = SentenceTransformer(
            self.model_name,
            device=self.device,
            trust_remote_code=False,
        )

        self.model.max_seq_length = min(
            self.model.max_seq_length,
            EMBEDDING_MAX_LENGTH
        )

        self.tokenizer = self.model.tokenizer

        if hasattr(self.model, "get_embedding_dimension"):
            self.dimension = (
                self.model.get_embedding_dimension()
                )
        else:
            self.dimension = (
                self.model.get_sentence_embedding_dimension()
            )

        if self.dimension != EMBEDDING_DIMENSION:

            raise ValueError(
                f"Unexpected embedding dimension: "
                f"{self.dimension}"
            )

        logger.info(
            "Embedding dimension: %s",
            self.dimension
        )

        logger.info(
            "Model loaded in %.2f seconds",
            time.perf_counter() - start_time
        )

    # ======================================
    # TOKEN COUNTING
    # ======================================

    def count_model_tokens(
        self,
        text: str
    ) -> int:

        encoded = self.tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
            verbose=False,
        )

        return len(encoded["input_ids"])

    # ======================================
    # INPUT VALIDATION
    # ======================================

    def validate_texts(
        self,
        texts: list[str]
    ):

        if not texts:

            raise ValueError(
                "No input texts provided"
            )

        for index, text in enumerate(texts):

            if not isinstance(text, str):

                raise TypeError(
                    f"Invalid text at index {index}"
                )

            if not text.strip():

                raise ValueError(
                    f"Empty text at index {index}"
                )

    # ======================================
    # TOKENIZER COMPATIBILITY AUDIT
    # ======================================

    def audit_token_lengths(
        self,
        texts: list[str]
    ) -> dict:

        self.validate_texts(texts)

        token_lengths = np.array(
            [
                self.count_model_tokens(text)
                for text in texts
            ],
            dtype=np.int32
        )

        oversized_indices = np.flatnonzero(
            token_lengths > self.model.max_seq_length
        )

        return {

            "total_texts": len(texts),

            "model_max_length": (
                self.model.max_seq_length
            ),

            "minimum_tokens": int(
                token_lengths.min()
            ),

            "maximum_tokens": int(
                token_lengths.max()
            ),

            "average_tokens": round(
                float(token_lengths.mean()),
                2
            ),

            "oversized_count": int(
                len(oversized_indices)
            ),

            "oversized_indices": (
                oversized_indices.tolist()
            ),
        }

    # ======================================
    # EMBEDDING VALIDATION
    # ======================================

    def validate_embeddings(
        self,
        embeddings: np.ndarray,
        expected_rows: int
    ):

        expected_shape = (
            expected_rows,
            self.dimension
        )

        if embeddings.shape != expected_shape:

            raise ValueError(
                f"Invalid embedding shape: "
                f"{embeddings.shape}. "
                f"Expected: {expected_shape}"
            )

        if not np.isfinite(embeddings).all():

            raise ValueError(
                "Embeddings contain NaN or infinity"
            )

        if NORMALIZE_EMBEDDINGS:

            norms = np.linalg.norm(
                embeddings,
                axis=1
            )

            if not np.allclose(
                norms,
                1.0,
                atol=1e-4
            ):

                raise ValueError(
                    "Embeddings are not normalized"
                )

    # ======================================
    # DOCUMENT EMBEDDINGS
    # ======================================

    def embed_documents(
        self,
        texts: list[str],
        show_progress: bool = True
    ) -> np.ndarray:

        self.validate_texts(texts)

        audit = self.audit_token_lengths(texts)

        if audit["oversized_count"] > 0:

            raise ValueError(
                f'{audit["oversized_count"]} texts '
                "exceed the embedding model token limit. "
                "Split oversized chunks before embedding."
            )

        start_time = time.perf_counter()

        logger.info(
            "Embedding %s documents",
            len(texts)
        )

        embeddings = self.model.encode(

            texts,

            batch_size=self.batch_size,

            show_progress_bar=show_progress,

            convert_to_numpy=True,

            normalize_embeddings=(
                NORMALIZE_EMBEDDINGS
            ),
        )

        embeddings = np.ascontiguousarray(
            embeddings,
            dtype=np.float32
        )

        self.validate_embeddings(
            embeddings,
            expected_rows=len(texts)
        )

        elapsed = (
            time.perf_counter() - start_time
        )

        logger.info(
            "Generated %s embeddings in %.2f seconds",
            len(embeddings),
            elapsed
        )

        return embeddings

    # ======================================
    # QUERY EMBEDDINGS
    # ======================================

    def embed_query(
        self,
        query: str
    ) -> np.ndarray:

        self.validate_texts([query])

        instructed_query = (
            QUERY_INSTRUCTION + query
        )

        return self.embed_documents(
            [instructed_query],
            show_progress=False
        )

    # ======================================
    # COSINE SIMILARITY
    # ======================================

    @staticmethod
    def cosine_similarity(
        vector_a: np.ndarray,
        vector_b: np.ndarray
    ) -> float:

        vector_a = np.asarray(
            vector_a,
            dtype=np.float32
        ).reshape(-1)

        vector_b = np.asarray(
            vector_b,
            dtype=np.float32
        ).reshape(-1)

        denominator = (
            np.linalg.norm(vector_a)
            * np.linalg.norm(vector_b)
        )

        if denominator == 0:

            raise ValueError(
                "Cannot compare zero vectors"
            )

        return float(
            np.dot(vector_a, vector_b)
            / denominator
        )

    # ======================================
    # MODEL INFORMATION
    # ======================================

    def get_model_info(self) -> dict:

        return {

            "model_name": self.model_name,

            "device": self.device,

            "embedding_dimension": self.dimension,

            "batch_size": self.batch_size,

            "maximum_sequence_length": (
                self.model.max_seq_length
            ),

            "normalized": NORMALIZE_EMBEDDINGS,

            "dtype": "float32",
        }
