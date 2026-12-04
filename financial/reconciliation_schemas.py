from datetime import date
from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, Field

from financial.point_in_time_schemas import (
    FinancialFactVersion,
)


class ReconciliationStatus(str, Enum):

    EXACT = "exact"

    WITHIN_TOLERANCE = "within_tolerance"

    MISMATCH = "mismatch"

    INCOMPLETE = "incomplete"

    INCOMPATIBLE = "incompatible"


class ReconciliationResult(BaseModel):

    ticker: str

    fiscal_year: int

    metric: str

    as_of: date

    status: ReconciliationStatus

    annual_value: Decimal | None = None

    quarterly_sum: Decimal | None = None

    difference: Decimal | None = None

    absolute_difference: Decimal | None = None

    relative_difference_percent: Decimal | None = None

    tolerance: Decimal | None = None

    available_quarters: int = 0

    quarterly_values: dict[int, Decimal] = Field(
        default_factory=dict
    )

    sources: list[FinancialFactVersion] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    version: str = "1.0.0"
