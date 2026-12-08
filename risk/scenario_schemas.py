from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import (
    Field,
    field_validator,
    model_validator,
)

from risk.schemas import (
    RiskBaseModel,
    RiskEvidence,
)

from risk.settings import SUPPORTED_TICKERS

from risk.scenario_settings import (
    SCENARIO_VERSION,
    SCENARIO_LIMITATIONS,
)


class ScenarioAssumptions(RiskBaseModel):

    name: str = Field(
        default="custom",
        min_length=1,
        max_length=100,
    )

    revenue_shock: Decimal = Field(
        default=Decimal("0"),
        ge=-1,
        le=5,
    )

    margin_shock_bps: int = Field(
        default=0,
        ge=-10000,
        le=10000,
    )

    equity_shock: Decimal = Field(
        default=Decimal("0"),
        ge=-1,
        le=5,
    )

    current_asset_shock: Decimal = Field(
        default=Decimal("0"),
        ge=-1,
        le=5,
    )

    current_liability_shock: Decimal = Field(
        default=Decimal("0"),
        gt=-1,
        le=5,
    )


class FinancialScenarioRequest(RiskBaseModel):

    ticker: str

    fiscal_year: int = Field(
        ge=2000,
        le=2100,
    )

    as_of: date

    assumptions: ScenarioAssumptions

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, value):

        value = value.strip().upper()

        if value not in SUPPORTED_TICKERS:
            raise ValueError("Unsupported ticker")

        return value

    @model_validator(mode="after")
    def validate_cutoff(self):

        if self.fiscal_year > self.as_of.year:
            raise ValueError("Future fiscal year")

        return self


class FinancialBaseline(RiskBaseModel):

    revenue: Decimal = Field(gt=0)

    operating_income: Decimal

    current_assets: Decimal | None = Field(
        default=None,
        ge=0,
    )

    current_liabilities: Decimal | None = Field(
        default=None,
        gt=0,
    )


class FinancialScenarioImpact(RiskBaseModel):

    baseline_revenue: Decimal

    stressed_revenue: Decimal

    revenue_change: Decimal

    baseline_operating_margin: Decimal

    stressed_operating_margin: Decimal | None

    baseline_operating_income: Decimal

    stressed_operating_income: Decimal

    operating_income_change: Decimal

    operating_income_change_pct: Decimal | None

    baseline_current_ratio: Decimal | None = None

    stressed_current_ratio: Decimal | None = None

    current_ratio_change: Decimal | None = None


class FinancialScenarioResponse(RiskBaseModel):

    request: FinancialScenarioRequest

    status: Literal[
        "success",
        "partial",
        "unavailable",
        "blocked",
        "failed",
    ]

    baseline: FinancialBaseline | None = None

    impact: FinancialScenarioImpact | None = None

    evidence: list[RiskEvidence] = Field(
        default_factory=list,
        max_length=10,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=lambda: list(
            SCENARIO_LIMITATIONS
        ),
    )

    version: str = SCENARIO_VERSION

    @model_validator(mode="after")
    def validate_response(self):

        accepted = self.status in {
            "success",
            "partial",
        }

        if accepted:

            if (
                self.baseline is None
                or self.impact is None
                or not self.evidence
            ):
                raise ValueError(
                    "Accepted result requires baseline and evidence"
                )

        elif (
            self.baseline is not None
            or self.impact is not None
            or self.evidence
        ):
            raise ValueError(
                "Rejected response publishes data"
            )

        seen = set()

        for item in self.evidence:

            if item.evidence_id in seen:
                raise ValueError("Duplicate evidence")

            seen.add(item.evidence_id)

            if item.ticker != self.request.ticker:
                raise ValueError("Evidence scope violation")

            if item.source_type.value != "financial":
                raise ValueError("Invalid source type")

            if item.available_date is None:
                raise ValueError("Missing availability date")

            if not (
                item.observation_date
                <= item.available_date
                <= self.request.as_of
            ):
                raise ValueError("Evidence cutoff violation")

        return self


class PortfolioScenarioRequest(RiskBaseModel):

    initial_value: Decimal = Field(
        gt=0,
        le=Decimal("1000000000000"),
    )

    weights: dict[str, Decimal] = Field(
        min_length=1,
        max_length=5,
    )

    shocks: dict[str, Decimal] = Field(
        min_length=1,
        max_length=5,
    )

    @model_validator(mode="after")
    def validate_portfolio(self):

        if set(self.weights) != set(self.shocks):
            raise ValueError("Weight and shock scope mismatch")

        if not set(self.weights).issubset(
            SUPPORTED_TICKERS
        ):
            raise ValueError("Unsupported ticker")

        if any(
            not value.is_finite()
            or value < 0
            or value > 1
            for value in self.weights.values()
        ):
            raise ValueError("Invalid portfolio weight")

        if sum(self.weights.values()) != Decimal("1"):
            raise ValueError("Weights must sum to one")

        if any(
            not value.is_finite()
            or value < -1
            or value > 5
            for value in self.shocks.values()
        ):
            raise ValueError("Invalid equity shock")

        return self


class PortfolioScenarioResponse(RiskBaseModel):

    request: PortfolioScenarioRequest

    initial_value: Decimal

    stressed_value: Decimal

    portfolio_return: Decimal

    profit_loss: Decimal

    loss_contributions: dict[str, Decimal]

    scenario_type: Literal["hypothetical"] = (
        "hypothetical"
    )

    version: str = SCENARIO_VERSION
