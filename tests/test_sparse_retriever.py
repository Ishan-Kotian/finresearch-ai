
import pandas as pd
import pytest

from rag.sparse_retriever import (
    tokenize_financial_text,
    FinancialSparseRetriever,
)

from rag.retriever import RetrievalFilters


@pytest.fixture
def sparse_retriever():

    metadata = pd.DataFrame({

        "vector_id": [0, 1, 2, 3],

        "chunk_id": ["c1", "c2", "c3", "c4"],

        "document_id": ["d1", "d2", "d3", "d4"],

        "ticker": ["NVDA", "AAPL", "MSFT", "AMD"],

        "form": ["10-K"] * 4,

        "filing_date": ["2025-01-01"] * 4,

        "section_name": ["risk_factors"] * 4,

        "text": [

            "H100 GPU export restrictions",

            "iPhone smartphone revenue",

            "Azure cloud computing",

            "Semiconductor manufacturing costs"
        ]
    })

    return FinancialSparseRetriever(metadata)


def test_financial_tokenization():

    tokens = tokenize_financial_text(
        "H100 10-K 12.5% ASC 606"
    )

    assert tokens == [
        "h100",
        "10-k",
        "12.5%",
        "asc",
        "606"
    ]


def test_empty_tokenization():

    assert tokenize_financial_text("") == []


def test_keyword_retrieval(sparse_retriever):

    results = sparse_retriever.search(
        "H100"
    )

    assert len(results) == 1

    assert results.iloc[0]["ticker"] == "NVDA"


def test_sparse_ticker_filter(sparse_retriever):

    results = sparse_retriever.search(

        "H100",

        filters=RetrievalFilters(
            tickers=["AAPL"]
        )
    )

    assert results.empty


def test_unknown_keyword(sparse_retriever):

    results = sparse_retriever.search(
        "nonexistentkeywordxyz"
    )

    assert results.empty


def test_empty_sparse_query(sparse_retriever):

    with pytest.raises(ValueError):

        sparse_retriever.search("")


def test_invalid_sparse_top_k(sparse_retriever):

    with pytest.raises(ValueError):

        sparse_retriever.search(
            "H100",
            top_k=0
        )
