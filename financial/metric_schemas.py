from enum import Enum

from pydantic import BaseModel, ConfigDict


class MetricPeriodType(str, Enum):

    DURATION = "duration"

    INSTANT = "instant"


class FinancialStatement(str, Enum):

    INCOME_STATEMENT = "income_statement"

    BALANCE_SHEET = "balance_sheet"

    CASH_FLOW = "cash_flow"


class FinancialMetricDefinition(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    metric: str

    display_name: str

    description: str

    statement: FinancialStatement

    period_type: MetricPeriodType

    unit: str

    concepts: tuple[str, ...]

    aliases: tuple[str, ...]

    nonnegative: bool = False
