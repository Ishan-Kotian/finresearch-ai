from decimal import Decimal

from risk.scenario_schemas import (
    FinancialBaseline,
    ScenarioAssumptions,
)

from risk.scenario_calculations import (
    calculate_financial_stress,
)


DEFAULT_REVENUE_SHOCKS = (
    Decimal("-0.30"),
    Decimal("-0.20"),
    Decimal("-0.10"),
    Decimal("0"),
    Decimal("0.10"),
)

DEFAULT_MARGIN_SHOCKS = (
    -1000,
    -500,
    -250,
    0,
    250,
)


def build_sensitivity_matrix(
    baseline: FinancialBaseline,
    revenue_shocks=DEFAULT_REVENUE_SHOCKS,
    margin_shocks=DEFAULT_MARGIN_SHOCKS,
):

    revenue_shocks = list(revenue_shocks)

    margin_shocks = list(margin_shocks)

    if not (
        1 <= len(revenue_shocks) <= 20
        and 1 <= len(margin_shocks) <= 20
    ):
        raise ValueError("Invalid sensitivity dimensions")

    if (
        len(set(revenue_shocks))
        != len(revenue_shocks)
        or len(set(margin_shocks))
        != len(margin_shocks)
    ):
        raise ValueError("Duplicate scenario assumptions")

    records = []

    for revenue_shock in revenue_shocks:

        for margin_shock in margin_shocks:

            assumptions = ScenarioAssumptions(
                revenue_shock=revenue_shock,
                margin_shock_bps=margin_shock,
            )

            impact = calculate_financial_stress(
                baseline,
                assumptions,
            )

            records.append({
                "revenue_shock": str(revenue_shock),
                "margin_shock_bps": margin_shock,
                "stressed_revenue": str(
                    impact.stressed_revenue
                ),
                "stressed_operating_income": str(
                    impact.stressed_operating_income
                ),
                "operating_income_change": str(
                    impact.operating_income_change
                ),
                "operating_income_change_pct": (
                    str(impact.operating_income_change_pct)
                    if impact.operating_income_change_pct
                    is not None
                    else None
                ),
            })

    return records
