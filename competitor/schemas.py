from datetime import date

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    field_validator,
    model_validator,
)

from competitor.settings import (
    SUPPORTED_TICKERS,
    MAX_COMPANIES,
    MAX_METRICS,
    COMPETITOR_VERSION,
    COMPETITOR_LIMITATIONS,
)

from competitor.taxonomy import (
    RelationshipType,
    BusinessDomain,
)

from competitor.metric_registry import (
    COMPETITOR_METRICS,
)


class CompetitorBaseModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        allow_inf_nan=False,
    )


def normalize_ticker(value):

    value = value.strip().upper()

    if value not in SUPPORTED_TICKERS:
        raise ValueError("Unsupported ticker")

    return value


class PeerDiscoveryRequest(CompetitorBaseModel):

    ticker: str

    allowed_tickers: tuple[str, ...] = Field(
        default=SUPPORTED_TICKERS,
        min_length=1,
        max_length=MAX_COMPANIES,
    )

    relationship_types: tuple[RelationshipType, ...] = (
        RelationshipType.DIRECT,
        RelationshipType.PARTIAL,
    )

    top_k: int = Field(
        default=4,
        ge=1,
        le=4,
    )

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, value):

        return normalize_ticker(value)

    @field_validator("allowed_tickers")
    @classmethod
    def validate_scope(cls, values):

        values = tuple(
            normalize_ticker(value)
            for value in values
        )

        if len(values) != len(set(values)):
            raise ValueError("Duplicate company scope")

        return values

    @model_validator(mode="after")
    def validate_request(self):

        if self.ticker not in self.allowed_tickers:
            raise ValueError("Company outside allowed scope")

        if not self.relationship_types:
            raise ValueError("Relationship types required")

        if len(self.relationship_types) != len(
            set(self.relationship_types)
        ):
            raise ValueError("Duplicate relationship types")

        return self


class PeerMatch(CompetitorBaseModel):

    ticker: str

    company_name: str

    relationship: RelationshipType

    shared_domains: list[BusinessDomain]

    overlap_score: FiniteFloat = Field(
        ge=0,
        le=1,
    )

    rationale: str

    provenance: Literal["manual_curated"] = (
        "manual_curated"
    )


class PeerDiscoveryResponse(CompetitorBaseModel):

    request: PeerDiscoveryRequest

    status: Literal["success", "unavailable"]

    peers: list[PeerMatch] = Field(
        default_factory=list,
        max_length=4,
    )

    latency_ms: FiniteFloat = Field(
        default=0,
        ge=0,
    )

    limitations: list[str] = Field(
        default_factory=lambda: list(
            COMPETITOR_LIMITATIONS
        )
    )

    version: str = COMPETITOR_VERSION

    @model_validator(mode="after")
    def validate_response(self):

        seen = set()

        if len(self.peers) > self.request.top_k:
            raise ValueError("Peer limit exceeded")

        if self.status == "success" and not self.peers:
            raise ValueError("Successful result requires peers")

        if self.status == "unavailable" and self.peers:
            raise ValueError("Unavailable result contains peers")

        for peer in self.peers:

            if peer.ticker == self.request.ticker:
                raise ValueError("Self-comparison")

            if peer.ticker not in self.request.allowed_tickers:
                raise ValueError("Peer scope violation")

            if peer.ticker in seen:
                raise ValueError("Duplicate peer")

            if peer.relationship not in (
                self.request.relationship_types
            ):
                raise ValueError("Unexpected relationship")

            seen.add(peer.ticker)

        return self


class FinancialPeerRequest(CompetitorBaseModel):

    tickers: list[str] = Field(
        min_length=2,
        max_length=MAX_COMPANIES,
    )

    fiscal_year: int = Field(
        ge=2000,
        le=2100,
    )

    as_of: date

    metrics: list[str] = Field(
        min_length=1,
        max_length=MAX_METRICS,
    )

    @field_validator("tickers")
    @classmethod
    def validate_tickers(cls, values):

        values = [
            normalize_ticker(value)
            for value in values
        ]

        if len(values) != len(set(values)):
            raise ValueError("Duplicate companies")

        return values

    @field_validator("metrics")
    @classmethod
    def validate_metrics(cls, values):

        if len(values) != len(set(values)):
            raise ValueError("Duplicate metrics")

        if not set(values).issubset(
            COMPETITOR_METRICS
        ):
            raise ValueError("Unsupported metrics")

        return values

    @model_validator(mode="after")
    def validate_cutoff(self):

        if self.fiscal_year > self.as_of.year:
            raise ValueError("Future fiscal year")

        return self
