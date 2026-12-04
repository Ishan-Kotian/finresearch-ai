from datetime import date
from enum import Enum

from pydantic import BaseModel, ConfigDict


class PeriodKind(str, Enum):

    INSTANT = "instant"
    QUARTER = "quarter"
    YTD_6M = "ytd_6m"
    YTD_9M = "ytd_9m"
    ANNUAL = "annual"
    OTHER = "other"


class FiscalYearBoundary(BaseModel):

    model_config = ConfigDict(frozen=True)

    ticker: str
    fiscal_year: int
    start_date: date
    end_date: date
    duration_days: int


class ResolvedPeriod(BaseModel):

    ticker: str

    period_kind: PeriodKind

    start_date: date | None = None

    end_date: date

    duration_days: int | None = None

    fiscal_year: int | None = None

    fiscal_quarter: int | None = None

    filing_fiscal_year: int | None = None

    filing_fiscal_period: str | None = None

    resolution_method: str

    warnings: list[str] = []
