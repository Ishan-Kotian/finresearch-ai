from datetime import date
from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from config.settings import (
    RESEARCH_TOP_K,
    RESEARCH_MAX_TOP_K,
    RESEARCH_MAX_QUESTION_CHARS,
    RESEARCH_SUPPORTED_TICKERS,
)


class ResearchMode(str, Enum):

    FAST = "fast"

    DEEP = "deep"


class ResearchIntent(str, Enum):

    GENERAL = "general"

    FINANCIAL_PERFORMANCE = "financial_performance"

    REVENUE_ANALYSIS = "revenue_analysis"

    PROFITABILITY = "profitability"

    RISK_ANALYSIS = "risk_analysis"

    COMPETITIVE_ANALYSIS = "competitive_analysis"

    COMPANY_COMPARISON = "company_comparison"

    BUSINESS_STRATEGY = "business_strategy"

    CASH_FLOW = "cash_flow"

    MARKET_ANALYSIS = "market_analysis"


class ResearchRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    question: str = Field(
        min_length=3,
        max_length=RESEARCH_MAX_QUESTION_CHARS,
    )

    tickers: list[str] = Field(
        default_factory=list
    )

    mode: ResearchMode = ResearchMode.FAST

    top_k: int = Field(
        default=RESEARCH_TOP_K,
        ge=1,
        le=RESEARCH_MAX_TOP_K,
    )

    start_date: date | None = None

    end_date: date | None = None

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):

        value = value.strip()

        if len(value) < 3:

            raise ValueError(
                "Question is too short"
            )

        return value

    @field_validator("tickers")
    @classmethod
    def validate_tickers(cls, values):

        normalized = list(
            dict.fromkeys(
                value.strip().upper()
                for value in values
            )
        )

        unsupported = set(normalized) - set(
            RESEARCH_SUPPORTED_TICKERS
        )

        if unsupported:

            raise ValueError(
                f"Unsupported tickers: {unsupported}"
            )

        return normalized

    @model_validator(mode="after")
    def validate_dates(self):

        if (
            self.start_date
            and self.end_date
            and self.start_date > self.end_date
        ):

            raise ValueError(
                "Start date must precede end date"
            )

        return self


class ResearchEvidence(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    evidence_id: str = Field(
        pattern=r"^E[0-9]{3}$"
    )

    chunk_id: str

    document_id: str

    ticker: str

    form: str

    filing_date: str

    section_name: str

    source_url: str

    text: str = Field(
        min_length=1
    )

    retrieval_rank: int = Field(
        ge=1
    )

    retrieval_score: float | None = None


class ResearchClaim(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    claim: str = Field(
        min_length=5
    )

    evidence_ids: list[str] = Field(
        min_length=1
    )

    @field_validator("evidence_ids")
    @classmethod
    def validate_evidence_ids(cls, values):

        if len(values) != len(set(values)):

            raise ValueError(
                "Duplicate evidence references"
            )

        for value in values:

            if not (
                len(value) == 4
                and value.startswith("E")
                and value[1:].isascii()
                and value[1:].isdigit()
            ):

                raise ValueError(
                    f"Invalid evidence ID: {value}"
                )

        return values


class GeneratedResearchAnswer(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    answer: str = Field(
        min_length=1
    )

    claims: list[ResearchClaim] = Field(
        default_factory=list
    )

    insufficient_evidence: bool = False

    limitations: list[str] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_claims(self):

        if (
            not self.insufficient_evidence
            and not self.claims
        ):

            raise ValueError(
                "A supported answer requires claims"
            )

        return self


class ResearchTelemetry(BaseModel):

    retrieval_latency_ms: float = Field(
        default=0,
        ge=0,
    )

    context_latency_ms: float = Field(
        default=0,
        ge=0,
    )

    generation_latency_ms: float = Field(
        default=0,
        ge=0,
    )

    validation_latency_ms: float = Field(
        default=0,
        ge=0,
    )

    total_latency_ms: float = Field(
        default=0,
        ge=0,
    )

    prompt_tokens: int = Field(
        default=0,
        ge=0,
    )

    completion_tokens: int = Field(
        default=0,
        ge=0,
    )

    retrieved_passages: int = Field(
        default=0,
        ge=0,
    )

    context_passages: int = Field(
        default=0,
        ge=0,
    )


class ResearchResponse(BaseModel):

    request_id: str

    question: str

    tickers: list[str]

    intent: ResearchIntent

    mode: ResearchMode

    answer: GeneratedResearchAnswer

    evidence: list[ResearchEvidence] = Field(
        default_factory=list
    )

    telemetry: ResearchTelemetry

    model: str

    prompt_version: str

    citations_validated: bool = False

    created_at: str

    @model_validator(mode="after")
    def validate_references(self):

        available_ids = [
            item.evidence_id
            for item in self.evidence
        ]

        if len(available_ids) != len(
            set(available_ids)
        ):

            raise ValueError(
                "Duplicate evidence IDs"
            )

        referenced_ids = {
            evidence_id
            for claim in self.answer.claims
            for evidence_id in claim.evidence_ids
        }

        unknown = referenced_ids - set(
            available_ids
        )

        if unknown:

            raise ValueError(
                f"Unknown evidence references: {unknown}"
            )

        return self
