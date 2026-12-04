from datetime import date
from decimal import Decimal
from enum import Enum

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    model_validator,
)


class SelectionPolicy(str, Enum):

    LATEST_AVAILABLE = "latest_available"

    FIRST_AVAILABLE = "first_available"


class FactStatus(str, Enum):

    FOUND = "found"

    NOT_FOUND = "not_found"

    CONFLICTING = "conflicting"


class FinancialFactRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    ticker: str

    metric: str

    start_date: date | None = None

    end_date: date

    as_of: date

    policy: SelectionPolicy = (
        SelectionPolicy.LATEST_AVAILABLE
    )

    @model_validator(mode="after")
    def validate_dates(self):

        if (
            self.start_date is not None
            and self.start_date > self.end_date
        ):
            raise ValueError(
                "Invalid reporting period"
            )

        return self


class FinancialFactVersion(BaseModel):

    ticker: str

    metric: str

    xbrl_concept: str

    value: Decimal

    unit: str

    start_date: date | None = None

    end_date: date

    filed_date: date

    accession: str

    form: str

    source_url: str


class FinancialFactResponse(BaseModel):

    request: FinancialFactRequest

    status: FactStatus

    selected: FinancialFactVersion | None = None

    eligible_disclosures: int = 0

    distinct_values: int = 0

    repeated_disclosures: int = 0

    value_changed: bool = False

    first_available_date: date | None = None

    latest_available_date: date | None = None

    history: list[FinancialFactVersion] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    latency_ms: float = 0

    version: str = "1.0.0"
