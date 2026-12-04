from datetime import date
from decimal import Decimal

from pydantic import BaseModel, Field

from financial.point_in_time_schemas import (
    FinancialFactVersion,
)


class CompanyMetricComparison(BaseModel):

    ticker: str

    fiscal_year: int

    start_date: date | None = None

    end_date: date | None = None

    value: Decimal | None = None

    unit: str

    sources: list[FinancialFactVersion] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )


class FinancialComparisonResponse(BaseModel):

    metric: str

    fiscal_year: int

    as_of: date

    companies: list[CompanyMetricComparison]

    available_companies: int

    missing_companies: list[str]

    identical_reporting_periods: bool

    reporting_end_date_spread_days: int | None = None

    warnings: list[str] = Field(
        default_factory=list
    )
