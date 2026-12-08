from datetime import date
from decimal import Decimal

import pytest

from pydantic import ValidationError

from risk.scenario_schemas import (
    FinancialBaseline,
    ScenarioAssumptions,
    FinancialScenarioRequest,
    PortfolioScenarioRequest,
)

from risk.scenario_calculations import (
    calculate_financial_stress,
    calculate_portfolio_stress,
)

from risk.scenario_engine import (
    get_scenario,
    FinancialScenarioEngine,
)

from risk.scenario_settings import SCENARIO_PRESETS

from risk.scenario_sensitivity import (
    build_sensitivity_matrix,
)


@pytest.fixture
def baseline():

    return FinancialBaseline(
        revenue="100000000000",
        operating_income="30000000000",
        current_assets="50000000000",
        current_liabilities="25000000000",
    )


def test_base_case(baseline):

    result = calculate_financial_stress(
        baseline,
        get_scenario("base_case"),
    )

    assert result.revenue_change == 0

    assert result.operating_income_change == 0

    assert result.stressed_current_ratio == 2


def test_revenue_and_margin_shock(baseline):

    result = calculate_financial_stress(
        baseline,
        ScenarioAssumptions(
            revenue_shock="-0.20",
            margin_shock_bps=-500,
        ),
    )

    assert result.stressed_revenue == Decimal(
        "80000000000"
    )

    assert result.stressed_operating_income == Decimal(
        "20000000000"
    )


def test_margin_basis_points(baseline):

    result = calculate_financial_stress(
        baseline,
        ScenarioAssumptions(
            margin_shock_bps=-100,
        ),
    )

    assert result.stressed_operating_margin == Decimal(
        "0.29"
    )


def test_liquidity_shock(baseline):

    result = calculate_financial_stress(
        baseline,
        ScenarioAssumptions(
            current_asset_shock="-0.20",
            current_liability_shock="0.25",
        ),
    )

    assert result.stressed_current_ratio == Decimal(
        "1.28"
    )


def test_zero_revenue(baseline):

    result = calculate_financial_stress(
        baseline,
        ScenarioAssumptions(
            revenue_shock="-1",
        ),
    )

    assert result.stressed_revenue == 0

    assert result.stressed_operating_income == 0

    assert result.stressed_operating_margin is None


@pytest.mark.parametrize(
    "income",
    ["0", "-100"],
)
def test_nonpositive_income(income):

    result = calculate_financial_stress(
        FinancialBaseline(
            revenue="1000",
            operating_income=income,
        ),
        ScenarioAssumptions(
            revenue_shock="-0.10",
        ),
    )

    assert result.operating_income_change_pct is None


def test_missing_liquidity():

    result = calculate_financial_stress(
        FinancialBaseline(
            revenue="1000",
            operating_income="300",
        ),
        ScenarioAssumptions(),
    )

    assert result.stressed_current_ratio is None


@pytest.mark.parametrize(
    "shock",
    ["-1.01", "5.01", "NaN", "Infinity"],
)
def test_invalid_revenue_shock(shock):

    with pytest.raises(ValidationError):

        ScenarioAssumptions(
            revenue_shock=shock
        )


@pytest.mark.parametrize(
    "shock",
    [-10001, 10001],
)
def test_invalid_margin_shock(shock):

    with pytest.raises(ValidationError):

        ScenarioAssumptions(
            margin_shock_bps=shock
        )


def test_zero_liabilities():

    with pytest.raises(ValidationError):

        FinancialBaseline(
            revenue="100",
            operating_income="30",
            current_liabilities="0",
        )


def test_future_fiscal_year():

    with pytest.raises(ValidationError):

        FinancialScenarioRequest(
            ticker="NVDA",
            fiscal_year=2027,
            as_of=date(2026, 11, 4),
            assumptions=ScenarioAssumptions(),
        )


def test_unknown_company():

    with pytest.raises(ValidationError):

        FinancialScenarioRequest(
            ticker="UNKNOWN",
            fiscal_year=2025,
            as_of=date(2026, 11, 4),
            assumptions=ScenarioAssumptions(),
        )


@pytest.mark.parametrize(
    "name",
    list(SCENARIO_PRESETS),
)
def test_scenario_presets(name, baseline):

    result = calculate_financial_stress(
        baseline,
        get_scenario(name),
    )

    assert result.stressed_revenue >= 0


def test_unknown_scenario():

    with pytest.raises(ValueError):

        get_scenario("unknown")


def test_portfolio_calculation():

    result = calculate_portfolio_stress(
        PortfolioScenarioRequest(
            initial_value="100000",
            weights={
                "NVDA": "0.60",
                "AMD": "0.40",
            },
            shocks={
                "NVDA": "-0.30",
                "AMD": "-0.20",
            },
        )
    )

    assert result.portfolio_return == Decimal("-0.26")

    assert result.stressed_value == Decimal("74000")

    assert result.profit_loss == Decimal("-26000")

    assert sum(
        result.loss_contributions.values()
    ) == -result.profit_loss


def test_total_portfolio_loss():

    result = calculate_portfolio_stress(
        PortfolioScenarioRequest(
            initial_value="1000",
            weights={"NVDA": "1"},
            shocks={"NVDA": "-1"},
        )
    )

    assert result.stressed_value == 0


def test_portfolio_gain():

    result = calculate_portfolio_stress(
        PortfolioScenarioRequest(
            initial_value="1000",
            weights={"NVDA": "1"},
            shocks={"NVDA": "0.20"},
        )
    )

    assert result.profit_loss == 200

    assert result.loss_contributions["NVDA"] == -200


@pytest.mark.parametrize(
    "weights,shocks",
    [
        (
            {"NVDA": "0.8"},
            {"NVDA": "-0.1"},
        ),
        (
            {"NVDA": "1"},
            {"AMD": "-0.1"},
        ),
        (
            {"NVDA": "1.2", "AMD": "-0.2"},
            {"NVDA": "-0.1", "AMD": "-0.1"},
        ),
        (
            {"NVDA": "1"},
            {"NVDA": "-1.1"},
        ),
        (
            {"UNKNOWN": "1"},
            {"UNKNOWN": "-0.1"},
        ),
    ],
)
def test_invalid_portfolio(weights, shocks):

    with pytest.raises(ValidationError):

        PortfolioScenarioRequest(
            initial_value="1000",
            weights=weights,
            shocks=shocks,
        )


def test_sensitivity_dimensions(baseline):

    records = build_sensitivity_matrix(baseline)

    assert len(records) == 25


def test_sensitivity_base_case(baseline):

    records = build_sensitivity_matrix(baseline)

    base = next(
        row for row in records
        if Decimal(row["revenue_shock"]) == 0
        and row["margin_shock_bps"] == 0
    )

    assert Decimal(
        base["operating_income_change"]
    ) == 0


def test_sensitivity_duplicate(baseline):

    with pytest.raises(ValueError):

        build_sensitivity_matrix(
            baseline,
            revenue_shocks=[0, 0],
        )


def test_sensitivity_empty(baseline):

    with pytest.raises(ValueError):

        build_sensitivity_matrix(
            baseline,
            revenue_shocks=[],
        )


class MissingPeriodEngine:

    def resolve_periods(self, ticker, request):

        return None, None


def test_missing_fiscal_period():

    result = FinancialScenarioEngine(
        financial_engine=MissingPeriodEngine()
    ).analyze(
        FinancialScenarioRequest(
            ticker="NVDA",
            fiscal_year=2025,
            as_of=date(2026, 11, 4),
            assumptions=ScenarioAssumptions(),
        )
    )

    assert result.status == "unavailable"

    assert result.impact is None

    assert not result.evidence
