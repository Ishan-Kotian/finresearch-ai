import math

from dataclasses import dataclass
from types import MappingProxyType

from risk.taxonomy import (
    RiskCategory,
    RiskSeverity,
    RiskDirection,
)

from risk.settings import RISK_POLICY_VERSION


@dataclass(frozen=True)
class RiskThreshold:

    name: str

    category: RiskCategory

    direction: RiskDirection

    moderate: float

    high: float

    critical: float

    unit: str = "ratio"

    minimum: float | None = None

    maximum: float | None = None

    version: str = RISK_POLICY_VERSION

    def __post_init__(self):

        boundaries = (
            self.moderate,
            self.high,
            self.critical,
        )

        if not all(
            math.isfinite(x) for x in boundaries
        ):
            raise ValueError("Nonfinite threshold")

        if self.direction == RiskDirection.HIGHER_IS_WORSE:

            if not (
                self.moderate < self.high < self.critical
            ):
                raise ValueError(
                    "Thresholds must be increasing"
                )

        elif self.direction == RiskDirection.LOWER_IS_WORSE:

            if not (
                self.moderate > self.high > self.critical
            ):
                raise ValueError(
                    "Thresholds must be decreasing"
                )

        else:
            raise ValueError("Invalid risk direction")

        for bound in (self.minimum, self.maximum):

            if bound is not None and not math.isfinite(bound):
                raise ValueError("Nonfinite domain bound")

        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("Invalid indicator domain")

        for value in boundaries:

            if self.minimum is not None and value < self.minimum:
                raise ValueError("Threshold outside domain")

            if self.maximum is not None and value > self.maximum:
                raise ValueError("Threshold outside domain")


THRESHOLDS = MappingProxyType({

    "annualized_volatility": RiskThreshold(
        name="annualized_volatility",
        category=RiskCategory.MARKET,
        direction=RiskDirection.HIGHER_IS_WORSE,
        moderate=0.20,
        high=0.35,
        critical=0.50,
        minimum=0.0,
    ),

    "drawdown_magnitude": RiskThreshold(
        name="drawdown_magnitude",
        category=RiskCategory.MARKET,
        direction=RiskDirection.HIGHER_IS_WORSE,
        moderate=0.10,
        high=0.20,
        critical=0.35,
        minimum=0.0,
        maximum=1.0,
    ),

    "historical_var": RiskThreshold(
        name="historical_var",
        category=RiskCategory.TAIL_RISK,
        direction=RiskDirection.HIGHER_IS_WORSE,
        moderate=0.02,
        high=0.04,
        critical=0.06,
    ),

    "expected_shortfall": RiskThreshold(
        name="expected_shortfall",
        category=RiskCategory.TAIL_RISK,
        direction=RiskDirection.HIGHER_IS_WORSE,
        moderate=0.03,
        high=0.05,
        critical=0.08,
    ),

    "revenue_growth": RiskThreshold(
        name="revenue_growth",
        category=RiskCategory.GROWTH,
        direction=RiskDirection.LOWER_IS_WORSE,
        moderate=0.10,
        high=0.0,
        critical=-0.10,
    ),

    "operating_margin": RiskThreshold(
        name="operating_margin",
        category=RiskCategory.PROFITABILITY,
        direction=RiskDirection.LOWER_IS_WORSE,
        moderate=0.20,
        high=0.10,
        critical=0.0,
    ),

    "free_cash_flow_margin": RiskThreshold(
        name="free_cash_flow_margin",
        category=RiskCategory.CASH_FLOW,
        direction=RiskDirection.LOWER_IS_WORSE,
        moderate=0.15,
        high=0.05,
        critical=0.0,
    ),

    "liabilities_to_assets": RiskThreshold(
        name="liabilities_to_assets",
        category=RiskCategory.SOLVENCY,
        direction=RiskDirection.HIGHER_IS_WORSE,
        moderate=0.40,
        high=0.60,
        critical=0.80,
        minimum=0.0,
    ),
})


def classify_risk(value, threshold):

    if value is None:
        return RiskSeverity.UNASSESSED

    if isinstance(value, bool):
        return RiskSeverity.UNASSESSED

    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError):
        return RiskSeverity.UNASSESSED

    if not math.isfinite(value):
        return RiskSeverity.UNASSESSED

    if (
        threshold.minimum is not None
        and value < threshold.minimum
    ):
        return RiskSeverity.UNASSESSED

    if (
        threshold.maximum is not None
        and value > threshold.maximum
    ):
        return RiskSeverity.UNASSESSED

    if threshold.direction == RiskDirection.HIGHER_IS_WORSE:

        if value >= threshold.critical:
            return RiskSeverity.CRITICAL

        if value >= threshold.high:
            return RiskSeverity.HIGH

        if value >= threshold.moderate:
            return RiskSeverity.MODERATE

    else:

        if value <= threshold.critical:
            return RiskSeverity.CRITICAL

        if value <= threshold.high:
            return RiskSeverity.HIGH

        if value <= threshold.moderate:
            return RiskSeverity.MODERATE

    return RiskSeverity.LOW


def assess_metric(name, value):

    if name not in THRESHOLDS:
        raise KeyError(f"Unknown risk metric: {name}")

    threshold = THRESHOLDS[name]

    severity = classify_risk(value, threshold)

    return {
        "metric": name,
        "category": threshold.category.value,
        "severity": severity.value,
        "policy_version": threshold.version,
    }


ADDITIONAL_FINANCIAL_THRESHOLDS = {

    "current_ratio": RiskThreshold(
        name="current_ratio",
        category=RiskCategory.LIQUIDITY,
        direction=RiskDirection.LOWER_IS_WORSE,
        moderate=1.5,
        high=1.0,
        critical=0.5,
        minimum=0.0,
    ),

    "cash_ratio": RiskThreshold(
        name="cash_ratio",
        category=RiskCategory.LIQUIDITY,
        direction=RiskDirection.LOWER_IS_WORSE,
        moderate=0.8,
        high=0.4,
        critical=0.2,
        minimum=0.0,
    ),

    "equity_to_assets": RiskThreshold(
        name="equity_to_assets",
        category=RiskCategory.SOLVENCY,
        direction=RiskDirection.LOWER_IS_WORSE,
        moderate=0.40,
        high=0.20,
        critical=0.0,
        maximum=1.0,
    ),

    "net_profit_margin": RiskThreshold(
        name="net_profit_margin",
        category=RiskCategory.PROFITABILITY,
        direction=RiskDirection.LOWER_IS_WORSE,
        moderate=0.15,
        high=0.05,
        critical=0.0,
    ),

    "operating_cash_flow_margin": RiskThreshold(
        name="operating_cash_flow_margin",
        category=RiskCategory.CASH_FLOW,
        direction=RiskDirection.LOWER_IS_WORSE,
        moderate=0.15,
        high=0.05,
        critical=0.0,
    ),

    "net_income_growth": RiskThreshold(
        name="net_income_growth",
        category=RiskCategory.GROWTH,
        direction=RiskDirection.LOWER_IS_WORSE,
        moderate=0.10,
        high=0.0,
        critical=-0.20,
    ),
}


THRESHOLDS = MappingProxyType({
    **THRESHOLDS,
    **ADDITIONAL_FINANCIAL_THRESHOLDS,
})
