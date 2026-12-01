import re

from datetime import date

from pydantic import BaseModel, Field

from research.schemas import (
    ResearchRequest,
    ResearchIntent,
    ResearchMode,
)

from research.entities import (
    extract_tickers,
    normalize_company_mentions,
)

from rag.retriever import RetrievalFilters


QUERY_UNDERSTANDING_VERSION = "1.0.0"


INTENT_KEYWORDS = {

    ResearchIntent.REVENUE_ANALYSIS: (
        "revenue",
        "sales",
        "revenue growth",
        "top line",
        "net sales",
        "revenue drivers",
    ),

    ResearchIntent.PROFITABILITY: (
        "profit",
        "profitability",
        "gross margin",
        "operating margin",
        "net income",
        "earnings",
        "ebitda",
    ),

    ResearchIntent.RISK_ANALYSIS: (
        "risk",
        "risks",
        "uncertainty",
        "regulation",
        "regulatory",
        "litigation",
        "exposure",
        "risk factors",
    ),

    ResearchIntent.COMPETITIVE_ANALYSIS: (
        "competition",
        "competitor",
        "competitors",
        "competitive advantage",
        "competitive landscape",
        "market share",
    ),

    ResearchIntent.BUSINESS_STRATEGY: (
        "strategy",
        "strategic",
        "investment",
        "innovation",
        "expansion",
        "acquisition",
        "research and development",
    ),

    ResearchIntent.CASH_FLOW: (
        "cash flow",
        "free cash flow",
        "operating cash flow",
        "capital expenditure",
        "capex",
        "liquidity",
        "working capital",
    ),

    ResearchIntent.MARKET_ANALYSIS: (
        "stock price",
        "share price",
        "volatility",
        "market capitalization",
        "stock performance",
        "shareholder return",
    ),

    ResearchIntent.FINANCIAL_PERFORMANCE: (
        "financial performance",
        "financial results",
        "balance sheet",
        "financial health",
        "financial position",
        "financial statements",
    ),
}


COMPARISON_KEYWORDS = (
    "compare",
    "comparison",
    "versus",
    "vs",
    "relative to",
    "better than",
    "difference between",
)


TOPIC_KEYWORDS = {

    "revenue": (
        "revenue",
        "sales",
    ),

    "growth": (
        "growth",
        "increase",
        "decline",
    ),

    "profitability": (
        "profit",
        "margin",
        "earnings",
        "net income",
    ),

    "artificial_intelligence": (
        "ai",
        "artificial intelligence",
        "generative ai",
        "machine learning",
    ),

    "data_center": (
        "data center",
        "datacenter",
    ),

    "cloud_computing": (
        "cloud",
        "azure",
        "cloud computing",
    ),

    "semiconductors": (
        "semiconductor",
        "semiconductors",
        "gpu",
        "gpus",
        "chips",
    ),

    "risk": (
        "risk",
        "risks",
        "uncertainty",
    ),

    "competition": (
        "competition",
        "competitor",
        "market share",
    ),

    "cash_flow": (
        "cash flow",
        "liquidity",
        "capex",
    ),

    "advertising": (
        "advertising",
        "advertisement",
        "advertisements",
    ),

    "supply_chain": (
        "supply chain",
        "inventory",
        "manufacturing",
    ),
}


class TemporalContext(BaseModel):

    fiscal_years: list[int] = Field(
        default_factory=list
    )

    calendar_years: list[int] = Field(
        default_factory=list
    )

    quarters: list[int] = Field(
        default_factory=list
    )

    start_date: date | None = None

    end_date: date | None = None

    relative_period: str | None = None


class QueryUnderstandingResult(BaseModel):

    original_question: str

    normalized_question: str

    tickers: list[str]

    intent: ResearchIntent

    secondary_intents: list[ResearchIntent] = Field(
        default_factory=list
    )

    topics: list[str] = Field(
        default_factory=list
    )

    temporal: TemporalContext

    mode: ResearchMode

    top_k: int

    is_multi_company: bool

    requires_clarification: bool = False

    clarification_reason: str | None = None

    filters: RetrievalFilters

    warnings: list[str] = Field(
        default_factory=list
    )

    version: str = QUERY_UNDERSTANDING_VERSION


def contains_keyword(
    text: str,
    keyword: str,
) -> bool:

    pattern = (
        r"(?<!\w)"
        + re.escape(keyword)
        + r"(?!\w)"
    )

    return bool(
        re.search(
            pattern,
            text,
            flags=re.IGNORECASE,
        )
    )


def classify_intent(
    question: str,
    tickers: list[str],
) -> tuple[ResearchIntent, list[ResearchIntent]]:

    scores = {}

    for intent, keywords in INTENT_KEYWORDS.items():

        score = sum(
            len(keyword.split())
            for keyword in keywords
            if contains_keyword(
                question,
                keyword,
            )
        )

        if score > 0:

            scores[intent] = score

    ordered = sorted(
        scores,
        key=lambda intent: (
            -scores[intent],
            intent.value,
        ),
    )

    comparison = (
        len(tickers) >= 2
        and any(
            contains_keyword(question, keyword)
            for keyword in COMPARISON_KEYWORDS
        )
    )

    if comparison:

        return (
            ResearchIntent.COMPANY_COMPARISON,
            ordered,
        )

    if not ordered:

        return ResearchIntent.GENERAL, []

    return ordered[0], ordered[1:]


def extract_topics(question: str) -> list[str]:

    return [
        topic
        for topic, keywords in TOPIC_KEYWORDS.items()
        if any(
            contains_keyword(question, keyword)
            for keyword in keywords
        )
    ]


def extract_temporal_context(
    question: str,
    start_date: date | None = None,
    end_date: date | None = None,
) -> TemporalContext:

    fiscal_matches = list(
        re.finditer(
            r"\b(?:FY|fiscal\s+year)\s*"
            r"(20\d{2}|\d{2})\b",
            question,
            flags=re.IGNORECASE,
        )
    )

    fiscal_years = []

    for match in fiscal_matches:

        year = int(match.group(1))

        if year < 100:

            year += 2000

        fiscal_years.append(year)

    calendar_text = question

    for match in reversed(fiscal_matches):

        calendar_text = (
            calendar_text[:match.start()]
            + " " * len(match.group())
            + calendar_text[match.end():]
        )

    calendar_years = [
        int(value)
        for value in re.findall(
            r"\b20\d{2}\b",
            calendar_text,
        )
    ]

    quarters = [
        int(value)
        for value in re.findall(
            r"\bQ([1-4])\b",
            question,
            flags=re.IGNORECASE,
        )
    ]

    quarter_words = {
        "first quarter": 1,
        "second quarter": 2,
        "third quarter": 3,
        "fourth quarter": 4,
    }

    for phrase, number in quarter_words.items():

        if contains_keyword(question, phrase):

            quarters.append(number)

    relative_period = None

    for phrase in (
        "latest",
        "most recent",
        "last quarter",
        "last year",
        "this quarter",
        "this year",
        "year over year",
    ):

        if contains_keyword(question, phrase):

            relative_period = phrase
            break

    return TemporalContext(
        fiscal_years=sorted(set(fiscal_years)),
        calendar_years=sorted(set(calendar_years)),
        quarters=sorted(set(quarters)),
        start_date=start_date,
        end_date=end_date,
        relative_period=relative_period,
    )


class FinancialQueryUnderstanding:

    def understand(
        self,
        request: ResearchRequest,
    ) -> QueryUnderstandingResult:

        question = request.question

        inferred_tickers = extract_tickers(
            question
        )

        tickers = (
            request.tickers
            or inferred_tickers
        )

        warnings = []

        conflict = (
            bool(request.tickers)
            and bool(inferred_tickers)
            and not set(inferred_tickers).issubset(
                request.tickers
            )
        )

        if conflict:

            warnings.append(
                "Explicit ticker filters conflict "
                "with companies mentioned in the question."
            )

        intent, secondary_intents = classify_intent(
            question,
            tickers,
        )

        topics = extract_topics(question)

        temporal = extract_temporal_context(
            question,
            start_date=request.start_date,
            end_date=request.end_date,
        )

        normalized_question = (
            normalize_company_mentions(question)
        )

        if (
            temporal.fiscal_years
            or temporal.calendar_years
            or temporal.quarters
            or temporal.relative_period
        ):

            warnings.append(
                "Inferred periods require downstream "
                "financial-period resolution. They have "
                "not been converted into filing-date filters."
            )

        requires_clarification = (
            not tickers or conflict
        )

        clarification_reason = None

        if not tickers:

            clarification_reason = (
                "Specify a supported company: "
                "NVIDIA, Apple, Microsoft, Alphabet, "
                "or AMD."
            )

        elif conflict:

            clarification_reason = (
                "Confirm which companies should "
                "be included in the research."
            )

        filters = RetrievalFilters(
            tickers=tickers or None,
            forms=["10-K", "10-Q"],
            start_date=request.start_date,
            end_date=request.end_date,
        )

        return QueryUnderstandingResult(
            original_question=question,
            normalized_question=normalized_question,
            tickers=tickers,
            intent=intent,
            secondary_intents=secondary_intents,
            topics=topics,
            temporal=temporal,
            mode=request.mode,
            top_k=request.top_k,
            is_multi_company=len(tickers) > 1,
            requires_clarification=requires_clarification,
            clarification_reason=clarification_reason,
            filters=filters,
            warnings=warnings,
        )
