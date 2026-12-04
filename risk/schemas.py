from datetime import date
from typing import Any
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    field_validator,
    model_validator,
)

from risk.settings import (
    SUPPORTED_TICKERS,
    MAX_COMPANIES,
    MAX_EVIDENCE_ITEMS,
    MAX_RISK_INDICATORS,
    RISK_VERSION,
    RISK_POLICY_VERSION,
    RISK_LIMITATIONS,
)

from risk.taxonomy import (
    RiskCategory,
    RiskSeverity,
    RiskEvidenceType,
    RiskStatus,
    CATEGORY_EVIDENCE_TYPES,
)


class RiskBaseModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        allow_inf_nan=False,
    )


class RiskResearchRequest(RiskBaseModel):

    question: str = Field(
        min_length=3,
        max_length=2000,
    )

    tickers: list[str] = Field(
        min_length=1,
        max_length=MAX_COMPANIES,
    )

    as_of: date

    start_date: date

    end_date: date

    fiscal_year: int | None = Field(
        default=None,
        ge=2000,
        le=2100,
    )

    categories: list[RiskCategory] = Field(
        default_factory=lambda: list(RiskCategory),
        min_length=1,
        max_length=len(RiskCategory),
    )

    include_qualitative: bool = True

    @field_validator("tickers")
    @classmethod
    def validate_tickers(cls, values):

        normalized = [
            value.strip().upper()
            for value in values
        ]

        if len(normalized) != len(set(normalized)):
            raise ValueError("Duplicate tickers")

        if not set(normalized).issubset(
            SUPPORTED_TICKERS
        ):
            raise ValueError("Unsupported company")

        return normalized

    @model_validator(mode="after")
    def validate_request(self):

        if self.start_date > self.end_date:
            raise ValueError("Invalid analysis period")

        if self.end_date > self.as_of:
            raise ValueError(
                "Analysis period exceeds cutoff"
            )

        if (
            self.fiscal_year is not None
            and self.fiscal_year > self.as_of.year
        ):
            raise ValueError(
                "Fiscal year exceeds cutoff year"
            )

        if len(self.categories) != len(
            set(self.categories)
        ):
            raise ValueError("Duplicate risk categories")

        return self


class RiskEvidence(RiskBaseModel):

    evidence_id: str = Field(
        min_length=1,
        max_length=100,
    )

    ticker: str

    source_type: RiskEvidenceType

    source_name: str = Field(
        min_length=1,
        max_length=300,
    )

    observation_date: date

    available_date: date | None = None

    source_url: str | None = None

    source_reference: str | None = None

    excerpt: str | None = Field(
        default=None,
        max_length=5000,
    )

    metadata: dict[str, Any] = Field(
        default_factory=dict
    )

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, value):

        value = value.strip().upper()

        if value not in SUPPORTED_TICKERS:
            raise ValueError("Unsupported ticker")

        return value


class RiskIndicator(RiskBaseModel):

    indicator_id: str = Field(
        min_length=1,
        max_length=100,
    )

    ticker: str

    category: RiskCategory

    name: str

    value: FiniteFloat | None = None

    unit: str | None = None

    severity: RiskSeverity = (
        RiskSeverity.UNASSESSED
    )

    rationale: str = Field(
        min_length=1,
        max_length=2000,
    )

    evidence_ids: list[str] = Field(
        default_factory=list,
        max_length=20,
    )

    policy_version: str = RISK_POLICY_VERSION

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, value):

        value = value.strip().upper()

        if value not in SUPPORTED_TICKERS:
            raise ValueError("Unsupported ticker")

        return value

    @model_validator(mode="after")
    def validate_indicator(self):

        if len(self.evidence_ids) != len(
            set(self.evidence_ids)
        ):
            raise ValueError("Duplicate evidence IDs")

        if self.severity != RiskSeverity.UNASSESSED:

            if not self.evidence_ids:
                raise ValueError(
                    "Classified risk requires evidence"
                )

            source_type = CATEGORY_EVIDENCE_TYPES[
                self.category
            ]

            if (
                source_type != RiskEvidenceType.SEC
                and self.value is None
            ):
                raise ValueError(
                    "Quantitative risk requires a value"
                )

        return self


class RiskCoverage(RiskBaseModel):

    requested: int = Field(ge=0)

    assessed: int = Field(ge=0)

    unassessed: int = Field(ge=0)

    coverage_ratio: FiniteFloat = Field(
        ge=0,
        le=1,
    )

    @model_validator(mode="after")
    def validate_coverage(self):

        if self.assessed + self.unassessed != self.requested:
            raise ValueError("Invalid coverage counts")

        expected = (
            self.assessed / self.requested
            if self.requested
            else 0.0
        )

        if abs(expected - self.coverage_ratio) > 1e-9:
            raise ValueError("Invalid coverage ratio")

        return self


class RiskAssessmentResponse(RiskBaseModel):

    request_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    request: RiskResearchRequest

    status: RiskStatus

    indicators: list[RiskIndicator] = Field(
        default_factory=list,
        max_length=MAX_RISK_INDICATORS,
    )

    evidence: list[RiskEvidence] = Field(
        default_factory=list,
        max_length=MAX_EVIDENCE_ITEMS,
    )

    coverage: RiskCoverage

    warnings: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=lambda: list(RISK_LIMITATIONS)
    )

    latency_ms: FiniteFloat = Field(
        default=0.0,
        ge=0,
    )

    version: str = RISK_VERSION

    @model_validator(mode="after")
    def validate_response(self):

        authorized = set(self.request.tickers)

        evidence_map = {}

        for item in self.evidence:

            if item.evidence_id in evidence_map:
                raise ValueError("Duplicate evidence ID")

            if item.ticker not in authorized:
                raise ValueError("Evidence scope violation")

            if item.observation_date > self.request.as_of:
                raise ValueError("Future observation")

            if (
                item.available_date is not None
                and item.available_date > self.request.as_of
            ):
                raise ValueError("Future evidence availability")

            if (
                item.source_type in {
                    RiskEvidenceType.FINANCIAL,
                    RiskEvidenceType.SEC,
                }
                and item.available_date is None
            ):
                raise ValueError(
                    "Financial and SEC evidence require "
                    "availability dates"
                )

            evidence_map[item.evidence_id] = item

        seen_indicators = set()

        assessed_pairs = set()

        expected_pairs = {
            (ticker, category)
            for ticker in self.request.tickers
            for category in self.request.categories
        }

        for indicator in self.indicators:

            if indicator.indicator_id in seen_indicators:
                raise ValueError("Duplicate indicator ID")

            seen_indicators.add(indicator.indicator_id)

            pair = (
                indicator.ticker,
                indicator.category,
            )

            if pair not in expected_pairs:
                raise ValueError("Indicator scope violation")

            expected_type = CATEGORY_EVIDENCE_TYPES[
                indicator.category
            ]

            for evidence_id in indicator.evidence_ids:

                item = evidence_map.get(evidence_id)

                if item is None:
                    raise ValueError("Unknown evidence ID")

                if item.ticker != indicator.ticker:
                    raise ValueError(
                        "Cross-company evidence mismatch"
                    )

                if item.source_type != expected_type:
                    raise ValueError(
                        "Incorrect evidence source type"
                    )

            if indicator.severity != RiskSeverity.UNASSESSED:
                assessed_pairs.add(pair)

        if self.coverage.requested != len(expected_pairs):
            raise ValueError("Incorrect requested coverage")

        if self.coverage.assessed != len(assessed_pairs):
            raise ValueError("Incorrect assessed coverage")

        if (
            self.status == RiskStatus.SUCCESS
            and self.coverage.coverage_ratio != 1.0
        ):
            raise ValueError(
                "Success requires complete category coverage"
            )

        if self.status in {
            RiskStatus.BLOCKED,
            RiskStatus.FAILED,
            RiskStatus.UNAVAILABLE,
        } and assessed_pairs:

            raise ValueError(
                "Rejected response cannot publish classified risk"
            )

        return self
