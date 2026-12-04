from datetime import timedelta
from decimal import Decimal

from pydantic import BaseModel, Field

from financial.point_in_time_schemas import (
    FactStatus,
    FinancialFactVersion,
)

from financial.period_classifier import classify_period

from financial.period_schemas import PeriodKind


class AnnualGrowthResult(BaseModel):

    ticker: str

    metric: str

    unit: str

    current_value: Decimal | None = None

    previous_value: Decimal | None = None

    absolute_change: Decimal | None = None

    growth_percent: Decimal | None = None

    sources: list[FinancialFactVersion] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )


def calculate_annual_growth(current, previous):

    c = current.request

    p = previous.request

    if (
        c.ticker != p.ticker
        or c.metric != p.metric
        or c.as_of != p.as_of
        or c.policy != p.policy
    ):

        raise ValueError(
            "Incompatible financial requests"
        )

    if c.start_date is None or p.start_date is None:

        raise ValueError(
            "Annual growth requires duration metrics"
        )

    for request in [c, p]:

        if classify_period(
            request.start_date,
            request.end_date,
        ) != PeriodKind.ANNUAL:

            raise ValueError(
                "Annual reporting periods required"
            )

    if p.end_date + timedelta(days=1) != c.start_date:

        raise ValueError(
            "Annual periods are not consecutive"
        )

    from financial.metric_registry import get_metric

    result = AnnualGrowthResult(
        ticker=c.ticker,
        metric=c.metric,
        unit=get_metric(c.metric).unit,
    )

    if any(
        response.status != FactStatus.FOUND
        or response.selected is None
        for response in [current, previous]
    ):

        result.warnings.append(
            "Annual financial value unavailable"
        )

        return result

    if current.selected.unit != previous.selected.unit:

        raise ValueError("Financial unit mismatch")

    result.current_value = current.selected.value

    result.previous_value = previous.selected.value

    result.sources = [
        current.selected,
        previous.selected,
    ]

    result.absolute_change = (
        result.current_value
        - result.previous_value
    )

    if result.previous_value > 0:

        result.growth_percent = (
            result.absolute_change
            / result.previous_value
            * Decimal("100")
        )

    else:

        result.warnings.append(
            "Nonpositive growth comparison base"
        )

    current_days = (
        c.end_date - c.start_date
    ).days + 1

    previous_days = (
        p.end_date - p.start_date
    ).days + 1

    if abs(current_days - previous_days) >= 7:

        result.warnings.append(
            "Fiscal years differ in duration; "
            "growth is not week-normalized"
        )

    if (
        current.selected.xbrl_concept
        != previous.selected.xbrl_concept
    ):

        result.warnings.append(
            "XBRL concepts differ between periods"
        )

    return result
