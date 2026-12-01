from datetime import date

import pytest

from research.entities import (
    extract_tickers,
    get_company_name,
    normalize_company_mentions,
)

from research.schemas import (
    ResearchRequest,
    ResearchIntent,
    ResearchMode,
)

from research.query_understanding import (
    FinancialQueryUnderstanding,
    classify_intent,
    extract_topics,
    extract_temporal_context,
)


@pytest.fixture
def engine():

    return FinancialQueryUnderstanding()


@pytest.mark.parametrize(
    "question,expected",
    [
        ("NVIDIA revenue", ["NVDA"]),
        ("Apple revenue", ["AAPL"]),
        ("Microsoft Azure", ["MSFT"]),
        ("Google advertising", ["GOOGL"]),
        ("Alphabet financial results", ["GOOGL"]),
        ("GOOG revenue", ["GOOGL"]),
        ("Advanced Micro Devices", ["AMD"]),
        ("Compare NVIDIA and AMD", ["NVDA", "AMD"]),
        ("Compare AMD and NVIDIA", ["AMD", "NVDA"]),
        ("NVDA and NVIDIA", ["NVDA"]),
        ("pineapple production", []),
        ("random question", []),
    ],
)
def test_entity_extraction(question, expected):

    assert extract_tickers(question) == expected


def test_company_name():

    assert get_company_name("nvda") == "NVIDIA"


def test_invalid_company_name():

    with pytest.raises(ValueError):

        get_company_name("INVALID")


def test_normalization():

    assert normalize_company_mentions(
        "Compare NVDA and GOOG"
    ) == "Compare NVIDIA and Alphabet"


@pytest.mark.parametrize(
    "question,tickers,expected",
    [
        (
            "What drives NVIDIA revenue?",
            ["NVDA"],
            ResearchIntent.REVENUE_ANALYSIS,
        ),
        (
            "Explain Apple's gross margin",
            ["AAPL"],
            ResearchIntent.PROFITABILITY,
        ),
        (
            "What are Microsoft's risk factors?",
            ["MSFT"],
            ResearchIntent.RISK_ANALYSIS,
        ),
        (
            "Analyze AMD free cash flow",
            ["AMD"],
            ResearchIntent.CASH_FLOW,
        ),
        (
            "Compare NVIDIA and AMD revenue",
            ["NVDA", "AMD"],
            ResearchIntent.COMPANY_COMPARISON,
        ),
        (
            "Analyze Google stock price",
            ["GOOGL"],
            ResearchIntent.MARKET_ANALYSIS,
        ),
        (
            "Explain NVIDIA competitive advantage",
            ["NVDA"],
            ResearchIntent.COMPETITIVE_ANALYSIS,
        ),
        (
            "Describe NVIDIA",
            ["NVDA"],
            ResearchIntent.GENERAL,
        ),
    ],
)
def test_intent_classification(
    question,
    tickers,
    expected,
):

    intent, _ = classify_intent(
        question,
        tickers,
    )

    assert intent == expected


def test_topic_extraction():

    topics = extract_topics(
        "NVIDIA AI data center revenue growth"
    )

    assert {
        "artificial_intelligence",
        "data_center",
        "revenue",
        "growth",
    }.issubset(topics)


def test_fiscal_year():

    result = extract_temporal_context(
        "NVIDIA FY2025 revenue"
    )

    assert result.fiscal_years == [2025]

    assert result.calendar_years == []


def test_short_fiscal_year():

    result = extract_temporal_context(
        "NVIDIA FY24 revenue"
    )

    assert result.fiscal_years == [2024]


def test_calendar_year():

    result = extract_temporal_context(
        "Revenue in 2024"
    )

    assert result.calendar_years == [2024]


def test_multiple_fiscal_years():

    result = extract_temporal_context(
        "Compare FY2024 and FY2025"
    )

    assert result.fiscal_years == [
        2024,
        2025,
    ]


def test_quarter():

    result = extract_temporal_context(
        "Apple Q3 FY2025 earnings"
    )

    assert result.quarters == [3]

    assert result.fiscal_years == [2025]


def test_quarter_words():

    result = extract_temporal_context(
        "Apple second quarter earnings"
    )

    assert result.quarters == [2]


def test_relative_period():

    result = extract_temporal_context(
        "Latest NVIDIA financial results"
    )

    assert result.relative_period == "latest"


def test_explicit_dates():

    result = extract_temporal_context(
        "NVIDIA revenue",
        start_date=date(2024, 1, 1),
        end_date=date(2025, 1, 1),
    )

    assert result.start_date == date(2024, 1, 1)

    assert result.end_date == date(2025, 1, 1)


def test_end_to_end(engine):

    result = engine.understand(
        ResearchRequest(
            question="Compare NVIDIA and AMD revenue in FY2025"
        )
    )

    assert result.tickers == ["NVDA", "AMD"]

    assert result.is_multi_company

    assert result.intent == ResearchIntent.COMPANY_COMPARISON

    assert result.temporal.fiscal_years == [2025]


def test_explicit_ticker(engine):

    result = engine.understand(
        ResearchRequest(
            question="What drives revenue growth?",
            tickers=["MSFT"],
        )
    )

    assert result.tickers == ["MSFT"]

    assert not result.requires_clarification


def test_ticker_conflict(engine):

    result = engine.understand(
        ResearchRequest(
            question="Analyze NVIDIA revenue",
            tickers=["AAPL"],
        )
    )

    assert result.requires_clarification

    assert result.warnings


def test_missing_company(engine):

    result = engine.understand(
        ResearchRequest(
            question="Analyze revenue growth"
        )
    )

    assert result.requires_clarification


def test_retrieval_filters(engine):

    result = engine.understand(
        ResearchRequest(
            question="Analyze Apple revenue"
        )
    )

    assert result.filters.tickers == ["AAPL"]

    assert result.filters.forms == ["10-K", "10-Q"]


def test_no_inferred_filing_date_filter(engine):

    result = engine.understand(
        ResearchRequest(
            question="Analyze Apple FY2025 revenue"
        )
    )

    assert result.filters.start_date is None

    assert result.filters.end_date is None

    assert result.warnings


def test_deep_mode(engine):

    result = engine.understand(
        ResearchRequest(
            question="Analyze NVIDIA risks",
            mode="deep",
        )
    )

    assert result.mode == ResearchMode.DEEP


def test_top_k_preserved(engine):

    result = engine.understand(
        ResearchRequest(
            question="Analyze NVIDIA risks",
            top_k=8,
        )
    )

    assert result.top_k == 8
