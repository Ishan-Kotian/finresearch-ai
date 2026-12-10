from datetime import date
from decimal import Decimal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from segments.taxonomy import SegmentType

from segments.settings import SUPPORTED_TICKERS


class HistoricalBaseModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )


class HistoricalSegmentRequest(HistoricalBaseModel):

    ticker: str

    segment_type: SegmentType

    prior_start: date

    prior_end: date

    current_start: date

    current_end: date

    as_of: date

    @model_validator(mode="after")
    def validate_periods(self):

        if self.ticker not in SUPPORTED_TICKERS:
            raise ValueError("Unsupported ticker")

        if not (
            self.prior_start
            <= self.prior_end
            < self.current_start
            <= self.current_end
            <= self.as_of
        ):
            raise ValueError("Invalid historical periods")

        prior_days = (
            self.prior_end - self.prior_start
        ).days + 1

        current_days = (
            self.current_end - self.current_start
        ).days + 1

        if abs(prior_days - current_days) > 7:
            raise ValueError(
                "Incomparable period durations"
            )

        return self


class SegmentGrowthRow(HistoricalBaseModel):

    canonical_id: str

    display_name: str

    prior_revenue: Decimal = Field(ge=0)

    current_revenue: Decimal = Field(ge=0)

    revenue_change: Decimal

    revenue_growth: Decimal | None

    growth_contribution: Decimal

    prior_share: Decimal = Field(ge=0, le=1)

    current_share: Decimal = Field(ge=0, le=1)

    share_change: Decimal

    prior_operating_margin: Decimal | None = None

    current_operating_margin: Decimal | None = None

    margin_change: Decimal | None = None

    prior_fact_id: str

    current_fact_id: str


class HistoricalConcentration(HistoricalBaseModel):

    prior_hhi: Decimal = Field(gt=0, le=1)

    current_hhi: Decimal = Field(gt=0, le=1)

    hhi_change: Decimal

    prior_effective_segments: Decimal

    current_effective_segments: Decimal

    prior_largest_share: Decimal

    current_largest_share: Decimal
