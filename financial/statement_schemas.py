from datetime import date
from decimal import Decimal

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    model_validator,
)

from financial.point_in_time_schemas import (
    FinancialFactVersion,
    SelectionPolicy,
    FactStatus,
)


class FinancialStatementRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    ticker: str

    start_date: date

    end_date: date

    as_of: date

    policy: SelectionPolicy = (
        SelectionPolicy.LATEST_AVAILABLE
    )

    @model_validator(mode="after")
    def validate_period(self):

        if self.start_date > self.end_date:
            raise ValueError("Invalid reporting period")

        if self.end_date > self.as_of:
            raise ValueError("Reporting period exceeds cutoff")

        return self


class FinancialStatementItem(BaseModel):

    metric: str

    display_name: str

    value: Decimal | None = None

    unit: str

    status: FactStatus

    source: FinancialFactVersion | None = None

    warnings: list[str] = Field(default_factory=list)


class DerivedFinancialMetric(BaseModel):

    metric: str

    value: Decimal | None = None

    unit: str

    formula: str

    inputs: dict[str, Decimal] = Field(
        default_factory=dict
    )

    sources: list[FinancialFactVersion] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(default_factory=list)


class FinancialStatementResponse(BaseModel):

    request: FinancialStatementRequest

    period_kind: str

    income_statement: list[FinancialStatementItem]

    balance_sheet: list[FinancialStatementItem]

    cash_flow_statement: list[FinancialStatementItem]

    derived_metrics: list[DerivedFinancialMetric]

    total_metrics: int

    available_metrics: int

    missing_metrics: list[str]

    conflicting_metrics: list[str]

    coverage_rate: float

    warnings: list[str] = Field(default_factory=list)

    latency_ms: float = 0

    version: str = "1.0.0"
