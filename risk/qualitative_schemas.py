from datetime import date

from pydantic import (
    Field,
    model_validator,
    FiniteFloat,
)

from risk.schemas import (
    RiskBaseModel,
    RiskResearchRequest,
    RiskEvidence,
    RiskCoverage,
)

from risk.taxonomy import (
    RiskCategory,
    RiskStatus,
    RiskSeverity,
    RiskEvidenceType,
)

from risk.qualitative_settings import (
    QUALITATIVE_CATEGORIES,
    QUALITATIVE_RISK_VERSION,
    QUALITATIVE_LIMITATIONS,
    MAX_QUALITATIVE_TASKS,
    MAX_CLAIMS_PER_TASK,
    MAX_SOURCES_PER_CLAIM,
)


class QualitativeRiskFinding(RiskBaseModel):

    finding_id: str

    ticker: str

    category: RiskCategory

    claim: str = Field(
        min_length=1,
        max_length=2000,
    )

    evidence_ids: list[str] = Field(
        min_length=1,
        max_length=MAX_SOURCES_PER_CLAIM,
    )

    severity: RiskSeverity = (
        RiskSeverity.UNASSESSED
    )

    @model_validator(mode="after")
    def validate_finding(self):

        if self.category not in QUALITATIVE_CATEGORIES:
            raise ValueError("Invalid qualitative category")

        if self.severity != RiskSeverity.UNASSESSED:
            raise ValueError(
                "Qualitative severity is not calibrated"
            )

        if len(self.evidence_ids) != len(
            set(self.evidence_ids)
        ):
            raise ValueError("Duplicate evidence IDs")

        return self


class QualitativeTaskResult(RiskBaseModel):

    task_id: str

    ticker: str

    category: RiskCategory

    status: str

    finding_count: int = Field(
        default=0,
        ge=0,
        le=MAX_CLAIMS_PER_TASK,
    )

    latency_ms: FiniteFloat = Field(
        default=0,
        ge=0,
    )


class QualitativeRiskResponse(RiskBaseModel):

    request: RiskResearchRequest

    status: RiskStatus

    findings: list[QualitativeRiskFinding] = Field(
        default_factory=list,
        max_length=(
            MAX_QUALITATIVE_TASKS
            * MAX_CLAIMS_PER_TASK
        ),
    )

    evidence: list[RiskEvidence] = Field(
        default_factory=list,
        max_length=(
            MAX_QUALITATIVE_TASKS
            * MAX_CLAIMS_PER_TASK
            * MAX_SOURCES_PER_CLAIM
        ),
    )

    tasks: list[QualitativeTaskResult] = Field(
        default_factory=list,
        max_length=MAX_QUALITATIVE_TASKS,
    )

    disclosure_coverage: RiskCoverage

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=lambda: list(
            QUALITATIVE_LIMITATIONS
        ),
    )

    latency_ms: FiniteFloat = Field(
        default=0,
        ge=0,
    )

    version: str = QUALITATIVE_RISK_VERSION

    @model_validator(mode="after")
    def validate_response(self):

        expected_pairs = {
            (ticker, category)
            for ticker in self.request.tickers
            for category in self.request.categories
            if category in QUALITATIVE_CATEGORIES
            and self.request.include_qualitative
        }

        evidence_map = {}

        for item in self.evidence:

            if item.evidence_id in evidence_map:
                raise ValueError("Duplicate evidence")

            if item.source_type != RiskEvidenceType.SEC:
                raise ValueError("Non-SEC evidence")

            if item.ticker not in self.request.tickers:
                raise ValueError("Evidence scope violation")

            if item.available_date is None:
                raise ValueError("Missing filing date")

            if item.available_date != item.observation_date:
                raise ValueError("Filing date mismatch")

            if not (
                self.request.start_date
                <= item.available_date
                <= self.request.end_date
                <= self.request.as_of
            ):
                raise ValueError("Evidence cutoff violation")

            evidence_map[item.evidence_id] = item

        covered = set()

        used_evidence = set()

        finding_ids = set()

        for finding in self.findings:

            pair = (
                finding.ticker,
                finding.category,
            )

            if pair not in expected_pairs:
                raise ValueError("Finding scope violation")

            if finding.finding_id in finding_ids:
                raise ValueError("Duplicate finding")

            finding_ids.add(finding.finding_id)

            for key in finding.evidence_ids:

                source = evidence_map.get(key)

                if source is None:
                    raise ValueError("Unknown evidence ID")

                if source.ticker != finding.ticker:
                    raise ValueError(
                        "Cross-company citation"
                    )

                used_evidence.add(key)

            covered.add(pair)

        if used_evidence != set(evidence_map):
            raise ValueError("Unreferenced evidence")

        if (
            self.disclosure_coverage.requested
            != len(expected_pairs)
        ):
            raise ValueError("Requested coverage mismatch")

        if (
            self.disclosure_coverage.assessed
            != len(covered)
        ):
            raise ValueError("Disclosure coverage mismatch")

        if self.status in {
            RiskStatus.BLOCKED,
            RiskStatus.FAILED,
            RiskStatus.UNAVAILABLE,
        } and self.findings:

            raise ValueError(
                "Rejected response contains findings"
            )

        if (
            self.status == RiskStatus.SUCCESS
            and self.disclosure_coverage.coverage_ratio != 1
        ):
            raise ValueError("Incomplete success response")

        return self
