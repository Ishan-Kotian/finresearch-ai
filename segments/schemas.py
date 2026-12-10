from datetime import date
from decimal import Decimal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from segments.settings import SUPPORTED_TICKERS


class SegmentBaseModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        allow_inf_nan=False,
    )


class DimensionalFact(SegmentBaseModel):

    ticker: str

    accession: str

    form: str

    filing_date: date

    source_url: str

    document_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    fact_id: str

    context_id: str

    concept: str

    metric: str

    dimensions: dict[str, str]

    start_date: date | None = None

    end_date: date

    value: Decimal

    unit: str = "USD"

    decimals: str | None = None

    @model_validator(mode="after")
    def validate_fact(self):

        if self.ticker not in SUPPORTED_TICKERS:
            raise ValueError("Unsupported ticker")

        if self.form not in {"10-K", "10-Q"}:
            raise ValueError("Unsupported form")

        if not self.value.is_finite():
            raise ValueError("Nonfinite value")

        if self.unit != "USD":
            raise ValueError("Unsupported unit")

        if self.end_date > self.filing_date:
            raise ValueError("Future financial period")

        if (
            self.start_date is not None
            and self.start_date > self.end_date
        ):
            raise ValueError("Invalid period")

        if self.metric == "assets":
            if self.start_date is not None:
                raise ValueError("Assets require instant context")
        elif self.start_date is None:
            raise ValueError("Duration metric requires start date")

        if (
            self.metric == "revenue"
            and self.value < 0
        ):
            raise ValueError("Negative revenue")

        return self


class SegmentRequest(SegmentBaseModel):

    ticker: str

    axis: str = Field(min_length=1)

    start_date: date

    end_date: date

    as_of: date

    revenue_concept: str = (
        "RevenueFromContractWithCustomerExcludingAssessedTax"
    )

    members: list[str] = Field(
        min_length=1,
        max_length=100,
    )

    @model_validator(mode="after")
    def validate_request(self):

        self_ticker = self.ticker.strip().upper()

        if self_ticker not in SUPPORTED_TICKERS:
            raise ValueError("Unsupported ticker")

        if self.ticker != self_ticker:
            raise ValueError("Ticker must be uppercase")

        if not (
            self.start_date
            <= self.end_date
            <= self.as_of
        ):
            raise ValueError("Invalid date range")

        if len(self.members) != len(set(self.members)):
            raise ValueError("Duplicate members")

        return self
