from decimal import Decimal

from risk.scenario_schemas import (
    FinancialBaseline,
    ScenarioAssumptions,
    FinancialScenarioImpact,
    PortfolioScenarioRequest,
    PortfolioScenarioResponse,
)


ONE = Decimal("1")

BPS = Decimal("10000")


def calculate_financial_stress(
    baseline: FinancialBaseline,
    assumptions: ScenarioAssumptions,
):

    baseline = FinancialBaseline.model_validate(
        baseline.model_dump()
    )

    assumptions = ScenarioAssumptions.model_validate(
        assumptions.model_dump()
    )

    baseline_margin = (
        baseline.operating_income
        / baseline.revenue
    )

    stressed_revenue = (
        baseline.revenue
        * (ONE + assumptions.revenue_shock)
    )

    assumed_margin = (
        baseline_margin
        + Decimal(assumptions.margin_shock_bps) / BPS
    )

    stressed_income = (
        stressed_revenue
        * assumed_margin
    )

    income_change = (
        stressed_income
        - baseline.operating_income
    )

    income_change_pct = (
        income_change / baseline.operating_income
        if baseline.operating_income > 0
        else None
    )

    baseline_ratio = None

    stressed_ratio = None

    ratio_change = None

    if (
        baseline.current_assets is not None
        and baseline.current_liabilities is not None
    ):

        baseline_ratio = (
            baseline.current_assets
            / baseline.current_liabilities
        )

        stressed_assets = (
            baseline.current_assets
            * (
                ONE
                + assumptions.current_asset_shock
            )
        )

        stressed_liabilities = (
            baseline.current_liabilities
            * (
                ONE
                + assumptions.current_liability_shock
            )
        )

        stressed_ratio = (
            stressed_assets
            / stressed_liabilities
        )

        ratio_change = (
            stressed_ratio - baseline_ratio
        )

    return FinancialScenarioImpact(
        baseline_revenue=baseline.revenue,
        stressed_revenue=stressed_revenue,
        revenue_change=(
            stressed_revenue - baseline.revenue
        ),
        baseline_operating_margin=baseline_margin,
        stressed_operating_margin=(
            assumed_margin
            if stressed_revenue > 0
            else None
        ),
        baseline_operating_income=(
            baseline.operating_income
        ),
        stressed_operating_income=stressed_income,
        operating_income_change=income_change,
        operating_income_change_pct=income_change_pct,
        baseline_current_ratio=baseline_ratio,
        stressed_current_ratio=stressed_ratio,
        current_ratio_change=ratio_change,
    )


def calculate_portfolio_stress(
    request: PortfolioScenarioRequest,
):

    request = PortfolioScenarioRequest.model_validate(
        request.model_dump()
    )

    contributions = {
        ticker: (
            -request.initial_value
            * weight
            * request.shocks[ticker]
        )
        for ticker, weight in request.weights.items()
    }

    portfolio_return = sum(
        weight * request.shocks[ticker]
        for ticker, weight in request.weights.items()
    )

    profit_loss = (
        request.initial_value
        * portfolio_return
    )

    return PortfolioScenarioResponse(
        request=request,
        initial_value=request.initial_value,
        stressed_value=(
            request.initial_value + profit_loss
        ),
        portfolio_return=portfolio_return,
        profit_loss=profit_loss,
        loss_contributions=contributions,
    )
