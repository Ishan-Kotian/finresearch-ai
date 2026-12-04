from datetime import date
from decimal import Decimal
from enum import Enum

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    model_validator,
)

from financial.point_in_time_schemas import (
    FinancialFactVersion,
    SelectionPolicy,
)


class QuarterlyStatus(str, Enum):

    REPORTED = "reported"
    DERIVED = "derived"
    UNAVAILABLE = "unavailable"
    CONFLICTING = "conflicting"
    UNSUPPORTED = "unsupported"


class QuarterlyFinancialRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    ticker: str
    metric: str

    fiscal_year_start: date

    quarter: int = Field(ge=1, le=4)

    quarter_start: date
    quarter_end: date

    as_of: date

    policy: SelectionPolicy = (
        SelectionPolicy.LATEST_AVAILABLE
    )

    @model_validator(mode="after")
    def validate_period(self):

        if not (
            self.fiscal_year_start
            <= self.quarter_start
            <= self.quarter_end
            <= self.as_of
        ):
            raise ValueError(
                "Invalid quarterly reporting dates"
            )

        if (
            self.quarter == 1
            and self.quarter_start
            != self.fiscal_year_start
        ):
            raise ValueError(
                "Q1 must begin at fiscal year start"
            )

        return self


class QuarterlyFinancialResponse(BaseModel):

    request: QuarterlyFinancialRequest

    status: QuarterlyStatus

    value: Decimal | None = None

    unit: str

    formula: str | None = None

    inputs: dict[str, Decimal] = Field(
        default_factory=dict
    )

    sources: list[FinancialFactVersion] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    latency_ms: float = 0

    version: str = "1.0.0"
