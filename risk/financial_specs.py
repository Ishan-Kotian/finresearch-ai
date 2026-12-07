from dataclasses import dataclass
from typing import Callable

from risk.taxonomy import RiskCategory

from risk.financial_calculations import (
    calculate_current_ratio,
    calculate_cash_ratio,
    calculate_liabilities_to_assets,
    calculate_equity_to_assets,
    calculate_margin,
    calculate_fcf_margin,
    calculate_growth,
)


@dataclass(frozen=True)
class FinancialRiskSpec:

    name: str

    category: RiskCategory

    inputs: tuple[str, ...]

    formula: str

    calculation: Callable


FINANCIAL_RISK_SPECS = (

    FinancialRiskSpec(
        "current_ratio",
        RiskCategory.LIQUIDITY,
        ("current_assets", "current_liabilities"),
        "current_assets / current_liabilities",
        calculate_current_ratio,
    ),

    FinancialRiskSpec(
        "cash_ratio",
        RiskCategory.LIQUIDITY,
        ("cash_equivalents", "current_liabilities"),
        "cash_equivalents / current_liabilities",
        calculate_cash_ratio,
    ),

    FinancialRiskSpec(
        "liabilities_to_assets",
        RiskCategory.SOLVENCY,
        ("total_liabilities", "total_assets"),
        "total_liabilities / total_assets",
        calculate_liabilities_to_assets,
    ),

    FinancialRiskSpec(
        "equity_to_assets",
        RiskCategory.SOLVENCY,
        ("shareholders_equity", "total_assets"),
        "shareholders_equity / total_assets",
        calculate_equity_to_assets,
    ),

    FinancialRiskSpec(
        "operating_margin",
        RiskCategory.PROFITABILITY,
        ("operating_income", "revenue"),
        "operating_income / revenue",
        calculate_margin,
    ),

    FinancialRiskSpec(
        "net_profit_margin",
        RiskCategory.PROFITABILITY,
        ("net_income", "revenue"),
        "net_income / revenue",
        calculate_margin,
    ),

    FinancialRiskSpec(
        "free_cash_flow_margin",
        RiskCategory.CASH_FLOW,
        (
            "operating_cash_flow",
            "capital_expenditure",
            "revenue",
        ),
        "(operating_cash_flow - capital_expenditure) / revenue",
        calculate_fcf_margin,
    ),

    FinancialRiskSpec(
        "operating_cash_flow_margin",
        RiskCategory.CASH_FLOW,
        ("operating_cash_flow", "revenue"),
        "operating_cash_flow / revenue",
        calculate_margin,
    ),

    FinancialRiskSpec(
        "revenue_growth",
        RiskCategory.GROWTH,
        ("revenue", "prior_revenue"),
        "(revenue - prior_revenue) / prior_revenue",
        calculate_growth,
    ),

    FinancialRiskSpec(
        "net_income_growth",
        RiskCategory.GROWTH,
        ("net_income", "prior_net_income"),
        "(net_income - prior_net_income) / prior_net_income",
        calculate_growth,
    ),
)


FINANCIAL_CATEGORIES = frozenset(
    spec.category
    for spec in FINANCIAL_RISK_SPECS
)
