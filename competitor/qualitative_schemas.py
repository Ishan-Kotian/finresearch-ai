from datetime import date

from typing import Literal

from pydantic import (
    Field,
    FiniteFloat,
    field_validator,
    model_validator,
)

from competitor.schemas import (
    CompetitorBaseModel,
    normalize_ticker,
)

from competitor.taxonomy import CompetitorStatus

from competitor.qualitative_taxonomy import (
    CompetitiveDimension,
    QualitativeTaskStatus,
    SWOTCategory,
    SWOT_MAPPING,
    DEFAULT_DIMENSIONS,
)

from agents.tools.sec_guard import is_sec_url


QUALITATIVE_VERSION = "1.0.0"


QUALITATIVE_LIMITATIONS = [

    "Findings represent company disclosures, "
    "not independently established competitive facts.",

    "Missing evidence does not establish "
    "the absence of a competitive advantage or threat.",

    "Verification is automated and may produce "
    "false acceptance or false rejection.",

    "SWOT categories are provisional research labels.",

    "Company coverage does not establish "
    "complete question coverage.",

    "Cross-company rankings are not inferred "
    "from qualitative disclosures.",

    "Filing publication dates enforce the "
    "historical information cutoff.",
]


class QualitativePeerRequest(CompetitorBaseModel):

    tickers: list[str] = Field(
        min_length=1,
        max_length=5,
    )

    as_of: date

    start_date: date | None = None

    dimensions: list[CompetitiveDimension] = Field(
        default_factory=lambda: list(DEFAULT_DIMENSIONS),
        min_length=1,
        max_length=10,
    )

    mode: Literal["fast", "deep"] = "fast"

    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
    )

    max_tasks: int = Field(
        default=10,
        ge=1,
        le=50,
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

    @field_validator("dimensions")
    @classmethod
    def validate_dimensions(cls, values):

        if len(values) != len(set(values)):

            raise ValueError("Duplicate research dimensions")

        return values

    @model_validator(mode="after")
    def validate_request(self):

        if (
            self.start_date
            and self.start_date > self.as_of
        ):

            raise ValueError("Invalid filing date range")

        return self


class CompetitiveResearchTask(CompetitorBaseModel):

    task_id: str

    ticker: str

    dimension: CompetitiveDimension

    question: str = Field(
        min_length=3,
        max_length=2000,
    )


class CompetitiveEvidence(CompetitorBaseModel):

    evidence_id: str

    ticker: str

    form: Literal["10-K", "10-Q"]

    filing_date: date

    section_name: str

    source_url: str

    document_id: str

    chunk_id: str

    text: str = Field(
        min_length=1,
    )

    content_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$",
    )

    @field_validator("source_url")
    @classmethod
    def validate_url(cls, value):

        if not is_sec_url(value):

            raise ValueError("Invalid SEC URL")

        return value


class CompetitiveFinding(CompetitorBaseModel):

    finding_id: str

    task_id: str

    ticker: str

    dimension: CompetitiveDimension

    claim: str = Field(
        min_length=1,
        max_length=4000,
    )

    evidence_ids: list[str] = Field(
        min_length=1,
        max_length=20,
    )

    swot_category: SWOTCategory | None = None

    verification_method: Literal[
        "upstream_automated_verification"
    ] = "upstream_automated_verification"

    human_verified: Literal[False] = False

    @model_validator(mode="after")
    def validate_finding(self):

        if len(self.evidence_ids) != len(
            set(self.evidence_ids)
        ):

            raise ValueError("Duplicate evidence references")

        if (
            self.swot_category
            != SWOT_MAPPING.get(self.dimension)
        ):

            raise ValueError("Unexpected SWOT category")

        return self


class CompetitiveTaskResult(CompetitorBaseModel):

    task: CompetitiveResearchTask

    status: QualitativeTaskStatus

    finding_ids: list[str] = Field(
        default_factory=list,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    latency_ms: FiniteFloat = Field(
        default=0,
        ge=0,
    )


class QualitativePeerResponse(CompetitorBaseModel):

    request_id: str

    request: QualitativePeerRequest

    status: CompetitorStatus

    tasks: list[CompetitiveTaskResult]

    findings: list[CompetitiveFinding] = Field(
        default_factory=list,
    )

    evidence: list[CompetitiveEvidence] = Field(
        default_factory=list,
    )

    requested_tasks: int = Field(ge=1)

    executed_tasks: int = Field(ge=0)

    covered_tasks: int = Field(ge=0)

    evidence_coverage: FiniteFloat = Field(
        ge=0,
        le=1,
    )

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

    version: str = QUALITATIVE_VERSION

    @model_validator(mode="after")
    def validate_response(self):

        expected = {

            (ticker, dimension)

            for ticker in self.request.tickers

            for dimension in self.request.dimensions
        }

        actual = {

            (item.task.ticker, item.task.dimension)

            for item in self.tasks
        }

        if actual != expected:

            raise ValueError("Research task scope mismatch")

        if len(self.tasks) != len(expected):

            raise ValueError("Duplicate research tasks")

        task_map = {
            item.task.task_id: item
            for item in self.tasks
        }

        if len(task_map) != len(self.tasks):

            raise ValueError("Duplicate task identifiers")

        source_map = {}

        for item in self.evidence:

            if item.evidence_id in source_map:

                raise ValueError("Duplicate evidence")

            if item.ticker not in self.request.tickers:

                raise ValueError("Evidence scope violation")

            if item.filing_date > self.request.as_of:

                raise ValueError("Future disclosure")

            if (
                self.request.start_date
                and item.filing_date < self.request.start_date
            ):

                raise ValueError("Disclosure outside date range")

            source_map[item.evidence_id] = item

        finding_map = {}

        cited_sources = set()

        for finding in self.findings:

            if finding.finding_id in finding_map:

                raise ValueError("Duplicate finding")

            task_result = task_map.get(
                finding.task_id
            )

            if task_result is None:

                raise ValueError("Unknown finding task")

            if (
                finding.ticker != task_result.task.ticker
                or finding.dimension
                != task_result.task.dimension
            ):

                raise ValueError("Finding scope mismatch")

            for evidence_id in finding.evidence_ids:

                source = source_map.get(evidence_id)

                if source is None:

                    raise ValueError("Unknown evidence reference")

                if source.ticker != finding.ticker:

                    raise ValueError("Cross-company citation")

                cited_sources.add(evidence_id)

            finding_map[finding.finding_id] = finding

        if cited_sources != set(source_map):

            raise ValueError("Uncited evidence")

        covered = 0

        executed = 0

        for item in self.tasks:

            expected_ids = {

                finding.finding_id

                for finding in self.findings

                if finding.task_id == item.task.task_id
            }

            if (
                set(item.finding_ids) != expected_ids
                or len(item.finding_ids) != len(expected_ids)
            ):

                raise ValueError("Task finding mismatch")

            if item.status != QualitativeTaskStatus.NOT_EXECUTED:

                executed += 1

            if item.status == QualitativeTaskStatus.EVIDENCE_AVAILABLE:

                if not expected_ids:

                    raise ValueError("Task missing findings")

                covered += 1

            elif expected_ids:

                raise ValueError("Unaccepted task contains findings")

        if self.requested_tasks != len(expected):

            raise ValueError("Invalid requested task count")

        if self.executed_tasks != executed:

            raise ValueError("Invalid executed task count")

        if executed > self.request.max_tasks:

            raise ValueError("Research budget exceeded")

        if self.covered_tasks != covered:

            raise ValueError("Invalid covered task count")

        expected_coverage = covered / len(expected)

        if abs(
            self.evidence_coverage - expected_coverage
        ) > 1e-10:

            raise ValueError("Invalid evidence coverage")

        if covered:

            if self.status != CompetitorStatus.PARTIAL:

                raise ValueError(
                    "Qualitative evidence is published as partial"
                )

        elif self.status not in {

            CompetitorStatus.UNAVAILABLE,

            CompetitorStatus.BLOCKED,

            CompetitorStatus.FAILED,
        }:

            raise ValueError("Invalid empty response status")

        return self
