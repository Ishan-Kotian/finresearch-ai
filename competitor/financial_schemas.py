from datetime import date
from decimal import Decimal

from typing import Literal

from pydantic import (
    Field,
    FiniteFloat,
    model_validator,
)

from competitor.schemas import (
    CompetitorBaseModel,
    FinancialPeerRequest,
)

from competitor.taxonomy import CompetitorStatus

from competitor.metric_registry import (
    COMPETITOR_METRICS,
)

from competitor.settings import (
    COMPETITOR_VERSION,
    COMPETITOR_LIMITATIONS,
)

from risk.schemas import RiskEvidence

from risk.taxonomy import RiskEvidenceType

from risk.financial_engine import is_sec_source


class FinancialPeerValue(CompetitorBaseModel):

    ticker: str

    metric: str

    unit: Literal["USD", "ratio"]

    value: Decimal | None = None

    period_start: date | None = None

    period_end: date | None = None

    prior_period_start: date | None = None

    prior_period_end: date | None = None

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    reason: str | None = None

    @model_validator(mode="after")
    def validate_value(self):

        if self.value is not None:

            if not self.value.is_finite():
                raise ValueError("Nonfinite financial value")

            if not self.evidence_ids:
                raise ValueError("Financial evidence required")

            if self.period_start is None or self.period_end is None:
                raise ValueError("Fiscal period required")

            if self.period_start > self.period_end:
                raise ValueError("Invalid fiscal period")

        if len(self.evidence_ids) != len(
            set(self.evidence_ids)
        ):
            raise ValueError("Duplicate evidence references")

        return self


class PeerMetricSummary(CompetitorBaseModel):

    metric: str

    unit: Literal["USD", "ratio"]

    comparable: bool

    available_companies: int = Field(ge=0)

    requested_companies: int = Field(ge=2)

    cohort_median: Decimal | None = None

    ranks: dict[str, int] = Field(
        default_factory=dict
    )

    gaps_to_median: dict[str, Decimal] = Field(
        default_factory=dict
    )

    reason: str | None = None

    @model_validator(mode="after")
    def validate_summary(self):

        if self.available_companies > self.requested_companies:
            raise ValueError("Invalid metric coverage")

        if not self.comparable:

            if (
                self.ranks
                or self.gaps_to_median
                or self.cohort_median is not None
            ):
                raise ValueError(
                    "Noncomparable metrics cannot be ranked"
                )

        return self


class FinancialPeerResponse(CompetitorBaseModel):

    request: FinancialPeerRequest

    status: CompetitorStatus

    values: list[FinancialPeerValue] = Field(
        default_factory=list,
        max_length=75,
    )

    summaries: list[PeerMetricSummary] = Field(
        default_factory=list,
        max_length=15,
    )

    evidence: list[RiskEvidence] = Field(
        default_factory=list
    )

    coverage_ratio: FiniteFloat = Field(
        ge=0,
        le=1,
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=lambda: list(
            COMPETITOR_LIMITATIONS
        )
    )

    latency_ms: FiniteFloat = Field(
        ge=0,
        default=0,
    )

    version: str = COMPETITOR_VERSION

    @model_validator(mode="after")
    def validate_response(self):

        evidence = {
            item.evidence_id: item
            for item in self.evidence
        }

        if len(evidence) != len(self.evidence):
            raise ValueError("Duplicate evidence")

        for source in self.evidence:

            if source.ticker not in self.request.tickers:
                raise ValueError("Evidence scope violation")

            if source.source_type != RiskEvidenceType.FINANCIAL:
                raise ValueError("Invalid evidence type")

            if (
                source.available_date is None
                or source.available_date > self.request.as_of
                or source.observation_date > self.request.as_of
                or source.available_date < source.observation_date
            ):
                raise ValueError("Evidence cutoff violation")

            if not is_sec_source(source.source_url):
                raise ValueError("Invalid SEC source")

        expected = {
            (ticker, metric)
            for ticker in self.request.tickers
            for metric in self.request.metrics
        }

        actual = set()

        available = 0

        for item in self.values:

            key = (item.ticker, item.metric)

            if key not in expected or key in actual:
                raise ValueError("Unexpected financial metric")

            actual.add(key)

            if item.unit != COMPETITOR_METRICS[item.metric].unit:
                raise ValueError("Metric unit mismatch")

            if item.period_end and item.period_end > self.request.as_of:
                raise ValueError("Future financial period")

            if item.value is not None:
                available += 1

            for evidence_id in item.evidence_ids:

                if evidence_id not in evidence:
                    raise ValueError("Unknown evidence reference")

                if evidence[evidence_id].ticker != item.ticker:
                    raise ValueError("Cross-company citation")

        expected_coverage = available / len(expected)

        if abs(self.coverage_ratio - expected_coverage) > 1e-12:
            raise ValueError("Coverage mismatch")

        if self.status in {
            CompetitorStatus.SUCCESS,
            CompetitorStatus.PARTIAL,
            CompetitorStatus.UNAVAILABLE,
        }:

            if actual != expected:
                raise ValueError("Incomplete metric response")

            summary_names = [
                item.metric
                for item in self.summaries
            ]

            if (
                len(summary_names) != len(set(summary_names))
                or set(summary_names) != set(self.request.metrics)
            ):
                raise ValueError("Incomplete metric summaries")

        for summary in self.summaries:

            if summary.metric not in self.request.metrics:
                raise ValueError("Unexpected summary")

            if not set(summary.ranks).issubset(
                self.request.tickers
            ):
                raise ValueError("Ranking scope violation")

            if not set(summary.gaps_to_median).issubset(
                self.request.tickers
            ):
                raise ValueError("Median scope violation")

        if self.status == CompetitorStatus.SUCCESS:

            if self.coverage_ratio != 1:
                raise ValueError("Incomplete successful result")

            if not all(item.comparable for item in self.summaries):
                raise ValueError("Noncomparable successful result")

        if self.status in {
            CompetitorStatus.FAILED,
            CompetitorStatus.BLOCKED,
        }:

            if self.values or self.evidence or self.summaries:
                raise ValueError("Failed result contains data")

        if self.status == CompetitorStatus.UNAVAILABLE and available:
            raise ValueError("Unavailable result contains values")

        return self
