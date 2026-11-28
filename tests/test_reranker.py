import numpy as np
import pytest

from rag.reranker import FinancialReranker
from rag.hybrid_retriever import HybridEvidence
from rag.research_retriever import FinancialResearchRetriever


# ==========================================
# MOCK TOKENIZER
# ==========================================

class FakeTokenizer:

    def encode(self, text, **kwargs):
        return text.split()

    def __call__(self, queries, passages, **kwargs):
        return {
            "length": [
                len(query.split())
                + len(passage.split())
                + 3
                for query, passage in zip(
                    queries, passages
                )
            ]
        }


# ==========================================
# MOCK CROSS-ENCODER
# ==========================================

class FakeCrossEncoder:

    def __init__(self, scores):
        self.scores = scores
        self.tokenizer = FakeTokenizer()

    def predict(self, pairs, **kwargs):
        return np.asarray(
            self.scores[:len(pairs)]
        )


# ==========================================
# TEST FIXTURES
# ==========================================

@pytest.fixture
def candidates():

    return [
        HybridEvidence(
            rank=i + 1,
            chunk_id=f"chunk-{i}",
            parent_chunk_id=f"parent-{i}",
            document_id=f"doc-{i}",
            ticker="NVDA",
            form="10-K",
            filing_date="2025-02-20",
            section_name="risk_factors",
            text=text,
            source_url="https://www.sec.gov/",
            dense_rank=i + 1,
            rrf_score=0.03 - i * 0.001,
        )
        for i, text in enumerate([
            "General business information",
            "GPU export restrictions and revenue risks",
            "Semiconductor manufacturing costs",
        ])
    ]


@pytest.fixture
def reranker():

    return FinancialReranker(
        device="cpu",
        model=FakeCrossEncoder(
            [0.2, 4.5, 1.3]
        ),
    )


# ==========================================
# TEST 1: RERANKING ORDER
# ==========================================

def test_reranking_order(reranker, candidates):

    response = reranker.rerank(
        "GPU export risks",
        candidates,
    )

    assert response.results[0].chunk_id == "chunk-1"


# ==========================================
# TEST 2: ORIGINAL RANK
# ==========================================

def test_original_rank_preserved(reranker, candidates):

    response = reranker.rerank(
        "GPU export risks",
        candidates,
    )

    assert response.results[0].original_rank == 2
    assert response.results[0].rank == 1


# ==========================================
# TEST 3: TOP K
# ==========================================

def test_top_k(reranker, candidates):

    response = reranker.rerank(
        "GPU export risks",
        candidates,
        top_k=2,
    )

    assert len(response.results) == 2


# ==========================================
# TEST 4: EMPTY CANDIDATES
# ==========================================

def test_empty_candidates(reranker):

    response = reranker.rerank(
        "GPU export risks",
        [],
    )

    assert response.results == []
    assert response.total_results == 0


# ==========================================
# TEST 5: EMPTY QUERY
# ==========================================

def test_empty_query(reranker, candidates):

    with pytest.raises(ValueError):

        reranker.rerank(
            "",
            candidates,
        )


# ==========================================
# TEST 6: INVALID TOP K
# ==========================================

def test_invalid_top_k(reranker, candidates):

    with pytest.raises(ValueError):

        reranker.rerank(
            "GPU risks",
            candidates,
            top_k=0,
        )


# ==========================================
# TEST 7: METADATA PRESERVATION
# ==========================================

def test_metadata_preserved(reranker, candidates):

    response = reranker.rerank(
        "GPU export risks",
        candidates,
    )

    result = response.results[0]

    assert result.ticker == "NVDA"
    assert result.document_id == "doc-1"
    assert result.source_url == "https://www.sec.gov/"
    assert result.rrf_score == candidates[1].rrf_score


# ==========================================
# TEST 8: DUPLICATE CANDIDATES
# ==========================================

def test_duplicate_candidates(reranker, candidates):

    with pytest.raises(ValueError):

        reranker.rerank(
            "GPU risks",
            [candidates[0], candidates[0]],
        )


# ==========================================
# TEST 9: INVALID SCORES
# ==========================================

def test_invalid_scores(candidates):

    reranker = FinancialReranker(
        device="cpu",
        model=FakeCrossEncoder(
            [np.nan, 1.0, 2.0]
        ),
    )

    with pytest.raises(ValueError):

        reranker.rerank(
            "GPU risks",
            candidates,
        )


# ==========================================
# TEST 10: SCORE COUNT MISMATCH
# ==========================================

def test_score_count_mismatch(candidates):

    reranker = FinancialReranker(
        device="cpu",
        model=FakeCrossEncoder([1.0]),
    )

    with pytest.raises(ValueError):

        reranker.rerank(
            "GPU risks",
            candidates,
        )


# ==========================================
# TEST 11: TRUNCATION DETECTION
# ==========================================

def test_truncation_detection(candidates):

    reranker = FinancialReranker(
        device="cpu",
        max_length=8,
        model=FakeCrossEncoder(
            [0.2, 4.5, 1.3]
        ),
    )

    response = reranker.rerank(
        "GPU risks",
        candidates,
    )

    assert response.truncated_candidates > 0
    assert response.results[0].reranker_truncated


# ==========================================
# TEST 12: INVALID CANDIDATE COUNT
# ==========================================

def test_invalid_research_candidate_count():

    retriever = FinancialResearchRetriever(
        hybrid_retriever=object(),
        reranker=object(),
    )

    with pytest.raises(ValueError):

        retriever.retrieve(
            query="GPU risks",
            candidate_k=5,
            top_k=10,
        )
