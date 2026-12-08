from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import (
    Field,
    FiniteFloat,
    field_validator,
    model_validator,
)

from risk.schemas import RiskBaseModel

from risk.settings import SUPPORTED_TICKERS

from risk.scenario_schemas import (
    ScenarioAssumptions,
    PortfolioScenarioRequest,
)

from agents.risk_settings import (
    RISK_AGENT_VERSION,
    RISK_AGENT_LIMITATIONS,
)


class RiskIntent(str, Enum):

    COMPREHENSIVE = "comprehensive"

    FINANCIAL = "financial"

    MARKET = "market"

    QUALITATIVE = "qualitative"

    FINANCIAL_STRESS = "financial_stress"

    PORTFOLIO_STRESS = "portfolio_stress"

    HISTORICAL_REPLAY = "historical_replay"


class RiskAgentStatus(str, Enum):

    SUCCESS = "success"

    PARTIAL = "partial"

    UNAVAILABLE = "unavailable"

    BLOCKED = "blocked"

    FAILED = "failed"

    CLARIFICATION_REQUIRED = (
        "clarification_required"
    )


ASSESSMENT_INTENTS = {
    RiskIntent.COMPREHENSIVE,
    RiskIntent.FINANCIAL,
    RiskIntent.MARKET,
    RiskIntent.QUALITATIVE,
}


class RiskAgentRequest(RiskBaseModel):

    question: str = Field(
        min_length=3,
        max_length=2000,
    )

    intent: RiskIntent

    tickers: list[str] = Field(
        min_length=1,
        max_length=5,
    )

    as_of: date

    start_date: date | None = None

    end_date: date | None = None

    fiscal_year: int | None = Field(
        default=None,
        ge=2000,
        le=2100,
    )

    assumptions: ScenarioAssumptions | None = None

    portfolio_value: Decimal | None = Field(
        default=None,
        gt=0,
        le=Decimal("1000000000000"),
    )

    weights: dict[str, Decimal] | None = None

    shocks: dict[str, Decimal] | None = None

    include_qualitative: bool = True

    @field_validator("tickers")
    @classmethod
    def normalize_tickers(cls, values):

        values = [
            item.strip().upper()
            for item in values
        ]

        if len(values) != len(set(values)):
            raise ValueError("Duplicate tickers")

        if not set(values).issubset(
            SUPPORTED_TICKERS
        ):
            raise ValueError("Unsupported ticker")

        return values

    @model_validator(mode="after")
    def validate_request(self):

        if (
            self.fiscal_year is not None
            and self.fiscal_year > self.as_of.year
        ):
            raise ValueError("Future fiscal year")

        if (
            self.start_date is None
        ) != (
            self.end_date is None
        ):
            raise ValueError(
                "Both analysis dates are required"
            )

        if self.start_date is not None:

            if not (
                self.start_date
                <= self.end_date
                <= self.as_of
            ):
                raise ValueError(
                    "Invalid analysis period"
                )

        portfolio_intents = {
            RiskIntent.PORTFOLIO_STRESS,
            RiskIntent.HISTORICAL_REPLAY,
        }

        if self.intent in ASSESSMENT_INTENTS:

            if self.start_date is None:
                raise ValueError(
                    "Assessment requires analysis dates"
                )

            if (
                self.intent in {
                    RiskIntent.COMPREHENSIVE,
                    RiskIntent.FINANCIAL,
                }
                and self.fiscal_year is None
            ):
                raise ValueError(
                    "Financial assessment requires fiscal year"
                )

            if (
                self.intent == RiskIntent.QUALITATIVE
                and not self.include_qualitative
            ):
                raise ValueError(
                    "Qualitative analysis is disabled"
                )

        if self.intent == RiskIntent.FINANCIAL_STRESS:

            if len(self.tickers) != 1:
                raise ValueError(
                    "Financial stress requires one company"
                )

            if self.fiscal_year is None:
                raise ValueError("Fiscal year required")

            if self.assumptions is None:
                raise ValueError("Shock assumptions required")

        elif self.assumptions is not None:

            raise ValueError(
                "Unexpected financial shock assumptions"
            )

        if self.intent in portfolio_intents:

            if (
                self.portfolio_value is None
                or self.weights is None
            ):
                raise ValueError(
                    "Portfolio value and weights required"
                )

            if set(self.weights) != set(self.tickers):
                raise ValueError(
                    "Portfolio scope mismatch"
                )

            if self.intent == RiskIntent.PORTFOLIO_STRESS:

                if self.shocks is None:
                    raise ValueError(
                        "Explicit portfolio shocks required"
                    )

                validated_shocks = self.shocks

            else:

                if self.shocks is not None:
                    raise ValueError(
                        "Historical replay derives its own shocks"
                    )

                if self.start_date is None:
                    raise ValueError(
                        "Historical replay requires dates"
                    )

                validated_shocks = {
                    ticker: Decimal("0")
                    for ticker in self.tickers
                }

            PortfolioScenarioRequest(
                initial_value=self.portfolio_value,
                weights=self.weights,
                shocks=validated_shocks,
            )

        elif any(
            item is not None
            for item in (
                self.portfolio_value,
                self.weights,
                self.shocks,
            )
        ):

            raise ValueError(
                "Unexpected portfolio parameters"
            )

        return self


class RiskAgentTelemetry(RiskBaseModel):

    engine_calls: int = Field(default=0, ge=0)

    routing_model_calls: int = Field(default=0, ge=0)

    engine_latency_ms: FiniteFloat = Field(
        default=0,
        ge=0,
    )

    total_latency_ms: FiniteFloat = Field(
        default=0,
        ge=0,
    )

    payload_bytes: int = Field(default=0, ge=0)

    validation_performed: bool = False


class RiskAgentResponse(RiskBaseModel):

    request_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    request: RiskAgentRequest

    status: RiskAgentStatus

    selected_engine: str | None = None

    answer: str = ""

    data: dict[str, Any] = Field(
        default_factory=dict
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=lambda: list(
            RISK_AGENT_LIMITATIONS
        )
    )

    telemetry: RiskAgentTelemetry = Field(
        default_factory=RiskAgentTelemetry
    )

    version: str = RISK_AGENT_VERSION

    @model_validator(mode="after")
    def validate_response(self):

        accepted = self.status in {
            RiskAgentStatus.SUCCESS,
            RiskAgentStatus.PARTIAL,
        }

        if accepted:

            if not self.data:
                raise ValueError(
                    "Accepted response requires data"
                )

            if not self.telemetry.validation_performed:
                raise ValueError(
                    "Accepted response requires validation"
                )

        elif self.data:

            raise ValueError(
                "Rejected response cannot publish data"
            )

        return self
