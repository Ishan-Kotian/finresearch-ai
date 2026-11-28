import logging
import time

import numpy as np
import torch

from sentence_transformers import CrossEncoder
from pydantic import BaseModel

from config.settings import (
    RERANKER_MODEL_NAME,
    RERANKER_MAX_LENGTH,
    RERANKER_BATCH_SIZE,
    RERANKER_TOP_K,
)

from rag.hybrid_retriever import HybridEvidence

logger = logging.getLogger(__name__)


def detect_reranker_device() -> str:
    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


class RerankedEvidence(HybridEvidence):
    original_rank: int
    reranker_score: float
    reranker_truncated: bool = False


class RerankingResponse(BaseModel):
    query: str
    model_name: str
    total_candidates: int
    total_results: int
    truncated_candidates: int
    reranking_latency_ms: float
    results: list[RerankedEvidence]


class FinancialReranker:

    def __init__(
        self,
        model_name: str = RERANKER_MODEL_NAME,
        device: str | None = None,
        batch_size: int = RERANKER_BATCH_SIZE,
        max_length: int = RERANKER_MAX_LENGTH,
        model=None,
    ):
        if batch_size <= 0:
            raise ValueError("Batch size must be positive")

        if max_length <= 0:
            raise ValueError("Maximum length must be positive")

        self.model_name = model_name
        self.device = device or detect_reranker_device()
        self.batch_size = batch_size
        self.max_length = max_length

        start = time.perf_counter()

        logger.info("Loading reranker: %s", model_name)
        logger.info("Reranker device: %s", self.device)

        self.model = (
            model
            if model is not None
            else CrossEncoder(
                model_name,
                device=self.device,
                max_length=max_length,
                trust_remote_code=False,
            )
        )

        logger.info(
            "Reranker loaded in %.2f seconds",
            time.perf_counter() - start,
        )

    def audit_pairs(
        self,
        query: str,
        candidates: list[HybridEvidence],
    ) -> list[bool]:

        pairs = self.model.tokenizer(
            [query] * len(candidates),
            [item.text for item in candidates],
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_length=True,
        )

        return [
            length > self.max_length
            for length in pairs["length"]
        ]

    def rerank(
        self,
        query: str,
        candidates: list[HybridEvidence],
        top_k: int = RERANKER_TOP_K,
    ) -> RerankingResponse:

        start = time.perf_counter()

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query = query.strip()

        if not candidates:
            return RerankingResponse(
                query=query,
                model_name=self.model_name,
                total_candidates=0,
                total_results=0,
                truncated_candidates=0,
                reranking_latency_ms=0,
                results=[],
            )

        candidate_ids = [
            item.chunk_id for item in candidates
        ]

        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("Duplicate candidate chunk IDs")

        query_tokens = self.model.tokenizer.encode(
            query,
            add_special_tokens=False,
            truncation=False,
        )

        if len(query_tokens) > self.max_length // 2:
            raise ValueError("Query is too long for reranking")

        truncated = self.audit_pairs(query, candidates)

        if any(truncated):
            logger.warning(
                "%s pairs exceed the reranker token limit",
                sum(truncated),
            )

        pairs = [
            (query, item.text)
            for item in candidates
        ]

        with torch.inference_mode():
            scores = self.model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
                activation_fn=torch.nn.Identity(),
                convert_to_numpy=True,
            )

        scores = np.asarray(
            scores,
            dtype=np.float64,
        ).reshape(-1)

        if len(scores) != len(candidates):
            raise ValueError("Reranker score count mismatch")

        if not np.isfinite(scores).all():
            raise ValueError("Invalid reranker scores")

        positions = sorted(
            range(len(candidates)),
            key=lambda i: (
                -scores[i],
                candidates[i].rank,
                candidates[i].chunk_id,
            ),
        )

        results = []

        for rank, position in enumerate(
            positions[:top_k],
            start=1,
        ):
            candidate = candidates[position]

            payload = candidate.model_dump()

            payload["original_rank"] = candidate.rank
            payload["rank"] = rank
            payload["reranker_score"] = float(scores[position])
            payload["reranker_truncated"] = bool(
                truncated[position]
            )

            results.append(
                RerankedEvidence(**payload)
            )

        latency = (time.perf_counter() - start) * 1000

        return RerankingResponse(
            query=query,
            model_name=self.model_name,
            total_candidates=len(candidates),
            total_results=len(results),
            truncated_candidates=sum(truncated),
            reranking_latency_ms=round(latency, 3),
            results=results,
        )
