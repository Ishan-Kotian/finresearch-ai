from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, Field


class NumericKind(str, Enum):

    MONEY = "money"
    PERCENT = "percent"
    PERCENTAGE_POINT = "percentage_point"
    NUMBER = "number"
    FISCAL_YEAR = "fiscal_year"
    YEAR = "year"
    QUARTER = "quarter"


class NumericStatus(str, Enum):

    MATCHED = "matched"
    UNMATCHED = "unmatched"
    PARTIAL = "partial"
    NOT_APPLICABLE = "not_applicable"


class NumericFact(BaseModel):

    raw_text: str

    kind: NumericKind

    value: Decimal

    currency: str | None = None

    start: int = Field(ge=0)

    end: int = Field(ge=0)


class NumericMatch(BaseModel):

    claim_fact: NumericFact

    matched: bool

    evidence_ids: list[str] = Field(
        default_factory=list
    )


class NumericClaimResult(BaseModel):

    claim: str

    status: NumericStatus

    total_facts: int

    matched_facts: int

    unmatched_facts: int

    matches: list[NumericMatch]


class NumericVerificationReport(BaseModel):

    total_claims: int

    matched_claims: int

    partial_claims: int

    unmatched_claims: int

    not_applicable_claims: int

    total_facts: int

    matched_facts: int

    numeric_match_rate: float | None

    latency_ms: float

    results: list[NumericClaimResult]
