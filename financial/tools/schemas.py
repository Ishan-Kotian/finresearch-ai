from datetime import date
from enum import Enum
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from financial.metric_registry import get_metric

from financial.point_in_time_schemas import SelectionPolicy


SUPPORTED_TICKERS = {
    "AAPL",
    "AMD",
    "GOOGL",
    "MSFT",
    "NVDA",
}


class ToolStatus(str, Enum):

    SUCCESS = "success"

    PARTIAL = "partial"

    UNAVAILABLE = "unavailable"

    BLOCKED = "blocked"

    ERROR = "error"


class BaseToolInput(BaseModel):

    model_config = ConfigDict(extra="forbid")

    as_of: date

    policy: SelectionPolicy = (
        SelectionPolicy.LATEST_AVAILABLE
    )


class CompanyInput(BaseToolInput):

    ticker: str

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, value):

        value = value.strip().upper()

        if value not in SUPPORTED_TICKERS:

            raise ValueError(
                f"Unsupported ticker: {value}"
            )

        return value


class MetricInput(CompanyInput):

    metric: str

    @field_validator("metric")
    @classmethod
    def validate_metric(cls, value):

        return get_metric(value).metric


class FinancialMetricInput(MetricInput):

    start_date: date | None = None

    end_date: date

    @model_validator(mode="after")
    def validate_dates(self):

        if self.end_date > self.as_of:

            raise ValueError(
                "Reporting date exceeds information cutoff"
            )

        if (
            self.start_date is not None
            and self.start_date > self.end_date
        ):

            raise ValueError("Invalid date range")

        return self


class AnnualStatementInput(CompanyInput):

    fiscal_year: int = Field(ge=1900, le=2100)


class AnnualMetricInput(MetricInput):

    fiscal_year: int = Field(ge=1900, le=2100)


class QuarterlyMetricInput(AnnualMetricInput):

    quarter: int = Field(ge=1, le=4)


class QuarterlyGrowthInput(QuarterlyMetricInput):

    comparison: str = Field(
        pattern="^(yoy|qoq)$"
    )


class ComparisonInput(BaseToolInput):

    tickers: list[str] = Field(
        min_length=2,
        max_length=5,
    )

    metric: str

    fiscal_year: int = Field(ge=1900, le=2100)

    @field_validator("tickers")
    @classmethod
    def validate_tickers(cls, values):

        values = [
            value.strip().upper()
            for value in values
        ]

        if any(
            value not in SUPPORTED_TICKERS
            for value in values
        ):

            raise ValueError("Unsupported company")

        if len(set(values)) != len(values):

            raise ValueError("Duplicate company")

        return values


class FinancialToolResult(BaseModel):

    tool_name: str

    status: ToolStatus

    data: dict[str, Any] = Field(
        default_factory=dict
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    latency_ms: float = 0

    version: str = "1.0.0"
