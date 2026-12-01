from types import SimpleNamespace

import pytest

from research.schemas import (
    ResearchRequest,
    ResearchMode,
)

from research.query_understanding import (
    FinancialQueryUnderstanding,
)

from research.retrieval_router import (
    FinancialRetrievalRouter,
    allocate_evidence_budget,
    interleave_company_results,
    build_research_evidence,
    get_retrieval_score,
)


def make_result(ticker, rank=1):

    return SimpleNamespace(
        chunk_id=f"{ticker}-chunk-{rank}",
        document_id=f"{ticker}-doc",
        ticker=ticker,
        form="10-K",
        filing_date="2025-02-01",
        section_name="Financial Results",
        source_url=(
            "https://www.sec.gov/"
            "Archives/example"
        ),
        text=f"{ticker} financial evidence {rank}",
        rrf_score=0.03,
        reranker_score=0.95,
    )


class FakeRetriever:

    def __init__(
        self,
        missing=None,
        wrong_ticker=False,
    ):

        self.calls = []

        self.missing = set(
            missing or []
        )

        self.wrong_ticker = wrong_ticker

    def retrieve(
        self,
        query,
        filters,
        top_k,
        **kwargs,
    ):

        ticker = filters.tickers[0]

        self.calls.append({
            "query": query,
            "ticker": ticker,
            "top_k": top_k,
            **kwargs,
        })

        if ticker in self.missing:

            return SimpleNamespace(
                results=[]
            )

        if self.wrong_ticker:

            ticker = "INVALID"

        return SimpleNamespace(
            results=[
                make_result(ticker, rank)
                for rank in range(1, top_k + 1)
            ]
        )


def make_plan(
    question="Analyze NVIDIA revenue",
    mode="fast",
    top_k=5,
):

    return FinancialQueryUnderstanding().understand(
        ResearchRequest(
            question=question,
            mode=mode,
            top_k=top_k,
        )
    )


def test_single_company_allocation():

    assert allocate_evidence_budget(
        ["NVDA"], 5
    ) == {"NVDA": 5}


def test_two_company_allocation():

    assert allocate_evidence_budget(
        ["NVDA", "AMD"], 5
    ) == {"NVDA": 3, "AMD": 2}


def test_three_company_allocation():

    assert allocate_evidence_budget(
        ["NVDA", "AMD", "AAPL"], 8
    ) == {
        "NVDA": 3,
        "AMD": 3,
        "AAPL": 2,
    }


def test_insufficient_budget():

    with pytest.raises(ValueError):

        allocate_evidence_budget(
            ["NVDA", "AMD"], 1
        )


def test_empty_tickers():

    with pytest.raises(ValueError):

        allocate_evidence_budget([], 5)


def test_duplicate_tickers():

    with pytest.raises(ValueError):

        allocate_evidence_budget(
            ["NVDA", "NVDA"], 5
        )


def test_interleaving():

    results = interleave_company_results(
        {
            "NVDA": [
                make_result("NVDA", 1),
                make_result("NVDA", 2),
            ],
            "AMD": [
                make_result("AMD", 1),
                make_result("AMD", 2),
            ],
        },
        top_k=4,
    )

    assert [
        item.ticker
        for item in results
    ] == [
        "NVDA", "AMD", "NVDA", "AMD"
    ]


def test_interleaving_deduplication():

    result = make_result("NVDA")

    output = interleave_company_results(
        {
            "NVDA": [result, result],
        },
        top_k=5,
    )

    assert len(output) == 1


def test_empty_interleaving():

    assert interleave_company_results(
        {}, top_k=5
    ) == []


def test_evidence_ids():

    evidence = build_research_evidence(
        [
            make_result("NVDA", 1),
            make_result("AMD", 1),
        ],
        ResearchMode.FAST,
    )

    assert [
        item.evidence_id
        for item in evidence
    ] == ["E001", "E002"]


def test_fast_score():

    assert get_retrieval_score(
        make_result("NVDA"),
        ResearchMode.FAST,
    ) == 0.03


def test_deep_score():

    assert get_retrieval_score(
        make_result("NVDA"),
        ResearchMode.DEEP,
    ) == 0.95


def test_invalid_score():

    result = make_result("NVDA")

    result.rrf_score = float("nan")

    with pytest.raises(ValueError):

        get_retrieval_score(
            result,
            ResearchMode.FAST,
        )


def test_lazy_initialization():

    router = FinancialRetrievalRouter()

    status = router.get_runtime_status()

    assert not status["hybrid_initialized"]

    assert not status["deep_initialized"]


def test_fast_retrieval():

    fake = FakeRetriever()

    router = FinancialRetrievalRouter(
        hybrid_retriever=fake
    )

    response = router.retrieve(
        make_plan()
    )

    assert response.total_results == 5

    assert response.mode == ResearchMode.FAST

    assert len(fake.calls) == 1

    assert not router.get_runtime_status()[
        "deep_initialized"
    ]


def test_deep_retrieval():

    fast = FakeRetriever()

    deep = FakeRetriever()

    router = FinancialRetrievalRouter(
        hybrid_retriever=fast,
        deep_retriever=deep,
    )

    response = router.retrieve(
        make_plan(mode="deep")
    )

    assert response.total_results == 5

    assert len(fast.calls) == 0

    assert len(deep.calls) == 1

    assert deep.calls[0]["candidate_k"] >= 20


def test_multi_company_retrieval():

    fake = FakeRetriever()

    router = FinancialRetrievalRouter(
        hybrid_retriever=fake
    )

    response = router.retrieve(
        make_plan(
            "Compare NVIDIA and AMD revenue"
        )
    )

    assert response.total_results == 5

    assert len(fake.calls) == 2

    assert fake.calls[0]["top_k"] == 3

    assert fake.calls[1]["top_k"] == 2

    assert [
        item.ticker
        for item in response.results
    ] == [
        "NVDA", "AMD", "NVDA",
        "AMD", "NVDA",
    ]


def test_missing_company():

    router = FinancialRetrievalRouter(
        hybrid_retriever=FakeRetriever(
            missing=["AMD"]
        )
    )

    response = router.retrieve(
        make_plan(
            "Compare NVIDIA and AMD revenue"
        )
    )

    assert response.missing_companies == [
        "AMD"
    ]

    assert response.total_results == 3

    assert response.warnings


def test_empty_retrieval():

    router = FinancialRetrievalRouter(
        hybrid_retriever=FakeRetriever(
            missing=["NVDA"]
        )
    )

    response = router.retrieve(
        make_plan()
    )

    assert response.total_results == 0

    assert response.missing_companies == [
        "NVDA"
    ]


def test_company_filter_violation():

    router = FinancialRetrievalRouter(
        hybrid_retriever=FakeRetriever(
            wrong_ticker=True
        )
    )

    with pytest.raises(
        RuntimeError,
        match="Company filter violation",
    ):

        router.retrieve(make_plan())


def test_clarification_required():

    router = FinancialRetrievalRouter(
        hybrid_retriever=FakeRetriever()
    )

    with pytest.raises(ValueError):

        router.retrieve(
            make_plan("Analyze revenue")
        )


def test_market_data_not_supported():

    router = FinancialRetrievalRouter(
        hybrid_retriever=FakeRetriever()
    )

    with pytest.raises(NotImplementedError):

        router.retrieve(
            make_plan(
                "Analyze NVIDIA stock price"
            )
        )


def test_unique_evidence_ids():

    router = FinancialRetrievalRouter(
        hybrid_retriever=FakeRetriever()
    )

    response = router.retrieve(
        make_plan(
            "Compare NVIDIA and AMD revenue"
        )
    )

    ids = [
        item.evidence_id
        for item in response.results
    ]

    assert len(ids) == len(set(ids))


def test_telemetry():

    router = FinancialRetrievalRouter(
        hybrid_retriever=FakeRetriever()
    )

    response = router.retrieve(make_plan())

    assert response.total_latency_ms >= 0

    assert response.company_statistics[
        0
    ].latency_ms >= 0


def test_temporal_warning_preserved():

    router = FinancialRetrievalRouter(
        hybrid_retriever=FakeRetriever()
    )

    response = router.retrieve(
        make_plan(
            "Analyze NVIDIA FY2025 revenue"
        )
    )

    assert any(
        "period" in warning.lower()
        for warning in response.warnings
    )
