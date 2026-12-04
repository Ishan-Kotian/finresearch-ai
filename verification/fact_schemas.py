from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, Field

from verification.numeric_schemas import NumericKind


class GrowthDirection(str, Enum):

    INCREASE = "increase"
    DECREASE = "decrease"
    UNCHANGED = "unchanged"
    UNKNOWN = "unknown"


class FactAlignmentStatus(str, Enum):

    MATCHED = "matched"
    MISMATCHED = "mismatched"
    AMBIGUOUS = "ambiguous"
    NOT_APPLICABLE = "not_applicable"


class FinancialFact(BaseModel):

    metric: str

    value: Decimal

    numeric_kind: NumericKind

    currency: str | None = None

    company: str | None = None

    fiscal_year: int | None = None

    quarter: int | None = None

    direction: GrowthDirection = (
        GrowthDirection.UNKNOWN
    )

    evidence_id: str | None = None

    raw_text: str

    start: int = Field(ge=0)

    end: int = Field(ge=0)


class FactExtractionResult(BaseModel):

    facts: list[FinancialFact] = Field(
        default_factory=list
    )

    unresolved_values: list[str] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )


class FactMatch(BaseModel):

    claim_fact: FinancialFact

    matched: bool

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    reason: str


class FactAlignmentResult(BaseModel):

    claim: str

    status: FactAlignmentStatus

    total_facts: int = 0

    matched_facts: int = 0

    unmatched_facts: int = 0

    matches: list[FactMatch] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    latency_ms: float = 0

    version: str = "1.0.0"
