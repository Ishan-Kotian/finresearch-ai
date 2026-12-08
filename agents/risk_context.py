from datetime import date
from decimal import Decimal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from risk.settings import SUPPORTED_TICKERS


class RiskResearchContext(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    as_of: date

    tickers: tuple[str, ...] = Field(
        min_length=1,
        max_length=5,
    )

    @field_validator("tickers")
    @classmethod
    def validate_tickers(cls, values):

        values = tuple(
            value.strip().upper()
            for value in values
        )

        if len(values) != len(set(values)):
            raise ValueError("Duplicate company scope")

        if not set(values).issubset(
            SUPPORTED_TICKERS
        ):
            raise ValueError("Unsupported company")

        return values


class PortfolioInputs(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    initial_value: Decimal = Field(
        gt=0,
        le=Decimal("1000000000000"),
    )

    weights: dict[str, Decimal]

    shocks: dict[str, Decimal] | None = None
