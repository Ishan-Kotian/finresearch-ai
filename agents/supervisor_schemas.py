from datetime import date
from decimal import Decimal
from enum import Enum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agents.schemas import AgentName, AgentResearchRequest
from agents.supervisor_charts import Chart
from agents.supervisor_settings import SUPERVISOR_VERSION


class SupervisorStatus(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"
    BLOCKED = "blocked"
    CLARIFICATION_REQUIRED = "clarification_required"


class TaskStatus(str, Enum):
    ANSWERED = "answered"
    NO_EVIDENCE = "no_evidence"
    UNAVAILABLE = "unavailable"
    BLOCKED = "blocked"
    FAILED = "failed"
    SKIPPED = "skipped"


class SupervisorRequest(AgentResearchRequest):
    # Optional LLM summary written on top of the checked findings.
    summarize: bool = False


class ResearchPeriod(BaseModel):
    model_config = ConfigDict(frozen=True)

    start: date
    end: date

    @model_validator(mode="after")
    def validate_order(self):
        if self.start > self.end:
            raise ValueError("Period start is after its end")
        return self


class SupervisorTask(BaseModel):
    task_id: str
    agent: AgentName
    question: str
    tickers: list[str]
    period: ResearchPeriod | None = None


class SupervisorPlan(BaseModel):
    tasks: list[SupervisorTask] = Field(default_factory=list)
    # Can differ by company: NVDA FY2026 and AMD FY2025 end a month apart.
    fiscal_years: dict[str, int] = Field(default_factory=dict)
    market_period: ResearchPeriod | None = None
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class Evidence(BaseModel):
    # `key` identifies the underlying source across specialists.
    # `evidence_id` (S001...) is assigned when results are merged.
    key: str
    evidence_id: str = ""
    source_type: str
    label: str
    ticker: str | None = None
    available_date: date | None = None
    url: str | None = None
    # The filing text a claim was checked against.
    passage: str = ""


class Finding(BaseModel):
    finding_id: str = ""
    task_id: str = ""
    agent: AgentName
    ticker: str | None = None
    statement: str = Field(min_length=1)
    evidence_keys: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)

    # Set only for values that two specialists can both report.
    metric: str | None = None
    value: Decimal | None = None
    period_end: date | None = None

    # Set for figures the report shows in a table instead of a sentence.
    row: str | None = None
    cell: str | None = None

    confirmed_by: list[AgentName] = Field(default_factory=list)


class RejectedFinding(BaseModel):
    finding: Finding
    reasons: list[str] = Field(min_length=1)


class TaskOutcome(BaseModel):
    task: SupervisorTask
    status: TaskStatus
    agent_status: str = ""
    findings: list[Finding] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    latency_ms: float = Field(default=0, ge=0)


class NarrativeSentence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=5, max_length=600)
    finding_ids: list[str] = Field(min_length=1, max_length=8)


class GeneratedNarrative(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sentences: list[NarrativeSentence] = Field(
        min_length=1, max_length=8
    )


class SupervisorResponse(BaseModel):
    request_id: str = Field(default_factory=lambda: uuid4().hex)
    request: SupervisorRequest
    status: SupervisorStatus
    message: str = ""
    plan: SupervisorPlan = Field(default_factory=SupervisorPlan)
    outcomes: list[TaskOutcome] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    rejected: list[RejectedFinding] = Field(default_factory=list)
    narrative: list[NarrativeSentence] = Field(default_factory=list)
    narrative_note: str = ""
    charts: list[Chart] = Field(default_factory=list)
    report: str = ""
    limitations: list[str] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)
    total_latency_ms: float = Field(default=0, ge=0)
    version: str = SUPERVISOR_VERSION

    @model_validator(mode="after")
    def validate_citations(self):
        known = {item.evidence_id for item in self.evidence}
        for finding in self.findings:
            if not finding.evidence_ids:
                raise ValueError("Published finding has no evidence")
            if not set(finding.evidence_ids) <= known:
                raise ValueError("Published finding cites unknown evidence")
        published = {item.finding_id for item in self.findings}
        for sentence in self.narrative:
            if not set(sentence.finding_ids) <= published:
                raise ValueError("Summary cites an unknown finding")
        return self
