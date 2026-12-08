from typing import Literal
from uuid import uuid4

from pydantic import (
    Field,
    FiniteFloat,
    model_validator,
)

from risk.schemas import (
    RiskBaseModel,
    RiskResearchRequest,
    RiskIndicator,
    RiskEvidence,
    RiskCoverage,
)

from risk.taxonomy import (
    RiskStatus,
    RiskSeverity,
    RiskEvidenceType,
    CATEGORY_EVIDENCE_TYPES,
)

from risk.qualitative_schemas import (
    QualitativeRiskFinding,
)

from risk.unified_settings import (
    DOMAIN_CATEGORIES,
    UNIFIED_RISK_VERSION,
    MAX_UNIFIED_EVIDENCE,
    MAX_UNIFIED_INDICATORS,
    MAX_UNIFIED_FINDINGS,
    UNIFIED_LIMITATIONS,
)


def make_coverage(requested, assessed):

    return RiskCoverage(
        requested=requested,
        assessed=assessed,
        unassessed=requested - assessed,
        coverage_ratio=(
            assessed / requested
            if requested else 0.0
        ),
    )


def expected_pairs(request, domains):

    categories = set()

    for domain in domains:

        if (
            domain == "qualitative"
            and not request.include_qualitative
        ):
            continue

        categories.update(
            DOMAIN_CATEGORIES[domain]
        )

    return {
        (ticker, category)
        for ticker in request.tickers
        for category in request.categories
        if category in categories
    }


class RiskDomainExecution(RiskBaseModel):

    domain: Literal[
        "financial",
        "market",
        "qualitative",
    ]

    status: RiskStatus

    indicator_count: int = Field(default=0, ge=0)

    finding_count: int = Field(default=0, ge=0)

    evidence_count: int = Field(default=0, ge=0)

    latency_ms: FiniteFloat = Field(default=0, ge=0)

    warnings: list[str] = Field(default_factory=list)


class CompanyRiskProfile(RiskBaseModel):

    ticker: str

    indicator_ids: list[str] = Field(default_factory=list)

    finding_ids: list[str] = Field(default_factory=list)

    evidence_ids: list[str] = Field(default_factory=list)

    quantitative_coverage: RiskCoverage

    qualitative_coverage: RiskCoverage

    severity_distribution: dict[str, int] = Field(
        default_factory=dict
    )


class UnifiedRiskResponse(RiskBaseModel):

    request_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    request: RiskResearchRequest

    status: RiskStatus

    indicators: list[RiskIndicator] = Field(
        default_factory=list,
        max_length=MAX_UNIFIED_INDICATORS,
    )

    findings: list[QualitativeRiskFinding] = Field(
        default_factory=list,
        max_length=MAX_UNIFIED_FINDINGS,
    )

    evidence: list[RiskEvidence] = Field(
        default_factory=list,
        max_length=MAX_UNIFIED_EVIDENCE,
    )

    executions: list[RiskDomainExecution] = Field(
        default_factory=list,
        max_length=3,
    )

    companies: list[CompanyRiskProfile] = Field(
        default_factory=list,
        max_length=5,
    )

    quantitative_coverage: RiskCoverage

    qualitative_coverage: RiskCoverage

    warnings: list[str] = Field(default_factory=list)

    limitations: list[str] = Field(
        default_factory=lambda: list(
            UNIFIED_LIMITATIONS
        )
    )

    latency_ms: FiniteFloat = Field(default=0, ge=0)

    version: str = UNIFIED_RISK_VERSION

    @model_validator(mode="after")
    def validate_response(self):

        request = self.request

        quantitative_expected = expected_pairs(
            request,
            ["financial", "market"],
        )

        qualitative_expected = expected_pairs(
            request,
            ["qualitative"],
        )

        evidence_map = {}

        for source in self.evidence:

            if source.evidence_id in evidence_map:
                raise ValueError("Duplicate evidence")

            if source.ticker not in request.tickers:
                raise ValueError("Evidence scope violation")

            if source.observation_date > request.as_of:
                raise ValueError("Future observation")

            if (
                source.available_date is not None
                and source.available_date > request.as_of
            ):
                raise ValueError("Future evidence availability")

            if source.source_type in {
                RiskEvidenceType.FINANCIAL,
                RiskEvidenceType.SEC,
            }:

                if source.available_date is None:
                    raise ValueError("Missing availability date")

                if source.available_date < source.observation_date:
                    raise ValueError("Invalid availability date")

            if source.source_type in {
                RiskEvidenceType.MARKET,
                RiskEvidenceType.SEC,
            }:

                if not (
                    request.start_date
                    <= source.observation_date
                    <= request.end_date
                ):
                    raise ValueError("Evidence outside analysis window")

            evidence_map[source.evidence_id] = source

        quantitative_covered = set()

        qualitative_covered = set()

        indicator_ids = set()

        finding_ids = set()

        used_evidence = set()

        def check_citations(item, source_type):

            for key in item.evidence_ids:

                source = evidence_map.get(key)

                if source is None:
                    raise ValueError("Unknown evidence reference")

                if source.ticker != item.ticker:
                    raise ValueError("Cross-company citation")

                if source.source_type != source_type:
                    raise ValueError("Evidence domain mismatch")

                used_evidence.add(key)

        for item in self.indicators:

            pair = (item.ticker, item.category)

            if pair not in quantitative_expected:
                raise ValueError("Indicator scope violation")

            if item.indicator_id in indicator_ids:
                raise ValueError("Duplicate indicator")

            indicator_ids.add(item.indicator_id)

            check_citations(
                item,
                CATEGORY_EVIDENCE_TYPES[item.category],
            )

            if item.severity != RiskSeverity.UNASSESSED:
                quantitative_covered.add(pair)

        for item in self.findings:

            pair = (item.ticker, item.category)

            if pair not in qualitative_expected:
                raise ValueError("Finding scope violation")

            if item.finding_id in finding_ids:
                raise ValueError("Duplicate finding")

            finding_ids.add(item.finding_id)

            if item.severity != RiskSeverity.UNASSESSED:
                raise ValueError("Unsupported qualitative severity")

            check_citations(
                item,
                RiskEvidenceType.SEC,
            )

            qualitative_covered.add(pair)

        if used_evidence != set(evidence_map):
            raise ValueError("Unreferenced evidence")

        for coverage, expected, covered in [
            (
                self.quantitative_coverage,
                quantitative_expected,
                quantitative_covered,
            ),
            (
                self.qualitative_coverage,
                qualitative_expected,
                qualitative_covered,
            ),
        ]:

            if coverage != make_coverage(
                len(expected),
                len(covered),
            ):
                raise ValueError("Coverage mismatch")

        domains = [
            item.domain
            for item in self.executions
        ]

        if len(domains) != len(set(domains)):
            raise ValueError("Duplicate domain execution")

        if self.status in {
            RiskStatus.BLOCKED,
            RiskStatus.FAILED,
        }:

            if self.indicators or self.findings or self.evidence:
                raise ValueError("Rejected response publishes results")

        if self.status == RiskStatus.SUCCESS:

            if (
                quantitative_covered != quantitative_expected
                or qualitative_covered != qualitative_expected
                or any(
                    item.status != RiskStatus.SUCCESS
                    for item in self.executions
                )
            ):
                raise ValueError("Incomplete success response")

        if self.status == RiskStatus.UNAVAILABLE:

            if quantitative_covered or qualitative_covered:
                raise ValueError("Unavailable response contains assessed risks")

        # Revalidate company-specific projections.

        if [item.ticker for item in self.companies] != request.tickers:
            raise ValueError("Company profile scope mismatch")

        from risk.unified_profiles import build_company_profiles

        expected_profiles = build_company_profiles(
            request,
            self.indicators,
            self.findings,
        )

        if self.companies != expected_profiles:
            raise ValueError("Company profile mismatch")

        return self
