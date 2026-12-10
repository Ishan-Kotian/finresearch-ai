from datetime import date
from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    model_validator,
)

from competitor.schemas import (
    FinancialPeerRequest,
    normalize_ticker,
)

from competitor.market_schemas import MarketPeerRequest

from competitor.qualitative_schemas import (
    QualitativePeerRequest,
)

from competitor.taxonomy import CompetitorStatus

from segments.schemas import SegmentRequest

from segments.historical_schemas import (
    HistoricalSegmentRequest,
)


UNIFIED_VERSION = "1.0.0"


class ResearchDomain(str, Enum):

    FINANCIAL = "financial"

    MARKET = "market"

    QUALITATIVE = "qualitative"

    SEGMENT = "segment"

    HISTORICAL_SEGMENT = "historical_segment"


class UnifiedBaseModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        allow_inf_nan=False,
    )


class UnifiedCompetitorRequest(UnifiedBaseModel):

    question: str = Field(
        min_length=3,
        max_length=2000,
    )

    target: str

    peers: list[str] = Field(
        min_length=1,
        max_length=4,
    )

    as_of: date

    financial: FinancialPeerRequest | None = None

    market: MarketPeerRequest | None = None

    qualitative: QualitativePeerRequest | None = None

    segment: SegmentRequest | None = None

    historical_segment: HistoricalSegmentRequest | None = None

    @property
    def tickers(self):

        return [self.target, *self.peers]

    @property
    def requested_domains(self):

        return [

            domain

            for domain in ResearchDomain

            if getattr(self, domain.value) is not None
        ]

    @model_validator(mode="after")
    def validate_scope(self):

        if normalize_ticker(self.target) != self.target:
            raise ValueError("Target must be normalized")

        if any(
            normalize_ticker(ticker) != ticker
            for ticker in self.peers
        ):
            raise ValueError("Peers must be normalized")

        if len(self.tickers) != len(set(self.tickers)):
            raise ValueError("Duplicate company scope")

        if not self.requested_domains:
            raise ValueError("No research domains selected")

        scope = set(self.tickers)

        for domain in self.requested_domains:

            request = getattr(self, domain.value)

            if request.as_of != self.as_of:
                raise ValueError("Information cutoff mismatch")

            if domain in {
                ResearchDomain.FINANCIAL,
                ResearchDomain.QUALITATIVE,
            }:

                if set(request.tickers) != scope:
                    raise ValueError("Company scope mismatch")

            elif domain == ResearchDomain.MARKET:

                if (
                    request.target != self.target
                    or set(request.peers) != set(self.peers)
                ):
                    raise ValueError("Market scope mismatch")

            else:

                if request.ticker not in scope:
                    raise ValueError("Segment scope mismatch")

        return self


class DomainResult(UnifiedBaseModel):

    domain: ResearchDomain

    status: CompetitorStatus

    data: dict | None = None

    warnings: list[str] = Field(default_factory=list)

    latency_ms: FiniteFloat = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_publication(self):

        accepted = self.status in {
            CompetitorStatus.SUCCESS,
            CompetitorStatus.PARTIAL,
        }

        if accepted and not self.data:
            raise ValueError("Accepted domain requires data")

        if not accepted and self.data is not None:
            raise ValueError("Rejected domain contains data")

        return self


class UnifiedCoverage(UnifiedBaseModel):

    requested_domains: int = Field(ge=1, le=5)

    successful_domains: int = Field(ge=0)

    partial_domains: int = Field(ge=0)

    unavailable_domains: int = Field(ge=0)

    blocked_domains: int = Field(ge=0)

    failed_domains: int = Field(ge=0)

    coverage_ratio: FiniteFloat = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_counts(self):

        total = (
            self.successful_domains
            + self.partial_domains
            + self.unavailable_domains
            + self.blocked_domains
            + self.failed_domains
        )

        if total != self.requested_domains:
            raise ValueError("Invalid domain counts")

        expected = (
            self.successful_domains
            + self.partial_domains
        ) / self.requested_domains

        if abs(expected - self.coverage_ratio) > 1e-12:
            raise ValueError("Coverage ratio mismatch")

        return self


class UnifiedCompetitorResponse(UnifiedBaseModel):

    request_id: str

    request: UnifiedCompetitorRequest

    status: CompetitorStatus

    results: list[DomainResult]

    coverage: UnifiedCoverage

    warnings: list[str] = Field(default_factory=list)

    limitations: list[str] = Field(default_factory=list)

    total_latency_ms: FiniteFloat = Field(ge=0)

    orchestration_llm_calls: int = Field(default=0, ge=0)

    version: str = UNIFIED_VERSION

    @model_validator(mode="after")
    def validate_response(self):

        expected = set(self.request.requested_domains)

        actual = [result.domain for result in self.results]

        if set(actual) != expected or len(actual) != len(expected):
            raise ValueError("Domain coverage mismatch")

        counts = {
            status: sum(
                result.status == status
                for result in self.results
            )
            for status in CompetitorStatus
        }

        coverage = self.coverage

        if coverage.requested_domains != len(expected):
            raise ValueError("Invalid requested domain count")

        for status, field in [
            (CompetitorStatus.SUCCESS, "successful_domains"),
            (CompetitorStatus.PARTIAL, "partial_domains"),
            (CompetitorStatus.UNAVAILABLE, "unavailable_domains"),
            (CompetitorStatus.BLOCKED, "blocked_domains"),
            (CompetitorStatus.FAILED, "failed_domains"),
        ]:

            if getattr(coverage, field) != counts[status]:
                raise ValueError("Domain count mismatch")

        if counts[CompetitorStatus.SUCCESS] == len(expected):
            expected_status = CompetitorStatus.SUCCESS

        elif (
            counts[CompetitorStatus.SUCCESS]
            or counts[CompetitorStatus.PARTIAL]
        ):
            expected_status = CompetitorStatus.PARTIAL

        elif counts[CompetitorStatus.BLOCKED]:
            expected_status = CompetitorStatus.BLOCKED

        elif counts[CompetitorStatus.FAILED]:
            expected_status = CompetitorStatus.FAILED

        else:
            expected_status = CompetitorStatus.UNAVAILABLE

        if self.status != expected_status:
            raise ValueError("Overall status mismatch")

        return self
