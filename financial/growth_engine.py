from decimal import Decimal
from datetime import timedelta

from pydantic import BaseModel, Field

from financial.quarterly_engine import ADDITIVE_METRICS

from financial.quarterly_schemas import (
    QuarterlyFinancialResponse,
    QuarterlyStatus,
)


AVAILABLE_STATUSES = {

    QuarterlyStatus.REPORTED,

    QuarterlyStatus.DERIVED,
}


class FinancialGrowthResult(BaseModel):

    ticker: str

    metric: str

    comparison: str

    current_value: Decimal | None = None

    previous_value: Decimal | None = None

    absolute_change: Decimal | None = None

    growth_percent: Decimal | None = None

    unit: str

    warnings: list[str] = Field(
        default_factory=list
    )


def validate_compatibility(current, previous):

    if current.request.ticker != previous.request.ticker:

        raise ValueError("Company mismatch")

    if current.request.metric != previous.request.metric:

        raise ValueError("Metric mismatch")

    if current.unit != previous.unit:

        raise ValueError("Unit mismatch")

    if current.request.as_of != previous.request.as_of:

        raise ValueError("Information cutoff mismatch")

    if current.request.policy != previous.request.policy:

        raise ValueError("Disclosure policy mismatch")


def calculate_growth(current, previous, comparison):

    validate_compatibility(current, previous)

    c = current.request

    p = previous.request

    if comparison == "yoy":

        if c.quarter != p.quarter:

            raise ValueError("Fiscal quarter mismatch")

        year_gap = (

            c.fiscal_year_start

            - p.fiscal_year_start
        ).days

        if not 350 <= year_gap <= 385:

            raise ValueError(
                "Periods are not consecutive fiscal years"
            )

    elif comparison == "qoq":

        if (
            p.quarter_end + timedelta(days=1)
            != c.quarter_start
        ):

            raise ValueError(
                "Quarters are not consecutive"
            )

        if c.quarter != p.quarter % 4 + 1:

            raise ValueError(
                "Fiscal quarter sequence mismatch"
            )

    else:

        raise ValueError(
            "Comparison must be yoy or qoq"
        )

    result = FinancialGrowthResult(

        ticker=c.ticker,

        metric=c.metric,

        comparison=comparison,

        current_value=current.value,

        previous_value=previous.value,

        unit=current.unit,
    )

    if any(

        item.status not in AVAILABLE_STATUSES
        or item.value is None

        for item in [current, previous]
    ):

        result.warnings.append(
            "One or more periods are unavailable"
        )

        return result

    result.absolute_change = (

        current.value - previous.value
    )

    if previous.value <= 0:

        result.warnings.append(
            "Percentage growth undefined for "
            "nonpositive previous value"
        )

        return result

    result.growth_percent = (

        result.absolute_change

        / previous.value

        * Decimal("100")
    )

    return result


def calculate_ttm(quarters):

    if len(quarters) != 4:

        raise ValueError(
            "TTM requires exactly four quarters"
        )

    quarters = sorted(

        quarters,

        key=lambda item: item.request.quarter_end,
    )

    first = quarters[0]

    if first.request.metric not in ADDITIVE_METRICS:

        raise ValueError(
            "TTM requires an additive financial metric"
        )

    for quarter in quarters:

        validate_compatibility(first, quarter)

        if (
            quarter.status not in AVAILABLE_STATUSES
            or quarter.value is None
        ):

            return None

    for previous, current in zip(
        quarters, quarters[1:]
    ):

        if (
            previous.request.quarter_end
            + timedelta(days=1)
            != current.request.quarter_start
        ):

            raise ValueError(
                "TTM quarters are not consecutive"
            )

        if (
            current.request.quarter
            != previous.request.quarter % 4 + 1
        ):

            raise ValueError(
                "Invalid fiscal quarter sequence"
            )

    return sum(

        (quarter.value for quarter in quarters),

        Decimal("0"),
    )
