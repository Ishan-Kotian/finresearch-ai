from datetime import date

from pydantic import (
    Field,
    FiniteFloat,
    field_validator,
    model_validator,
)

from competitor.schemas import (
    CompetitorBaseModel,
    normalize_ticker,
)

from competitor.taxonomy import CompetitorStatus

from competitor.settings import (
    COMPETITOR_VERSION,
    COMPETITOR_LIMITATIONS,
)

from market.schemas import MarketPriceType


class MarketPeerRequest(CompetitorBaseModel):

    target: str

    peers: list[str] = Field(
        min_length=1,
        max_length=4,
    )

    start_date: date

    end_date: date

    as_of: date

    price_type: MarketPriceType = (
        MarketPriceType.ADJUSTED_CLOSE
    )

    risk_free_rate: FiniteFloat = Field(
        default=0,
        gt=-1,
        le=1,
    )

    include_history: bool = False

    @field_validator("target")
    @classmethod
    def validate_target(cls, value):

        return normalize_ticker(value)

    @field_validator("peers")
    @classmethod
    def validate_peers(cls, values):

        values = [
            normalize_ticker(value)
            for value in values
        ]

        if len(values) != len(set(values)):

            raise ValueError("Duplicate peers")

        return values

    @model_validator(mode="after")
    def validate_request(self):

        if self.target in self.peers:

            raise ValueError(
                "Target cannot be in peer benchmark"
            )

        if not (
            self.start_date
            <= self.end_date
            <= self.as_of
        ):

            raise ValueError("Invalid date range")

        return self


class PeerPerformance(CompetitorBaseModel):

    ticker: str

    cumulative_return: FiniteFloat

    annualized_volatility: FiniteFloat | None = None

    sharpe_ratio: FiniteFloat | None = None

    maximum_drawdown: FiniteFloat


class RelativePerformance(CompetitorBaseModel):

    relative_return: FiniteFloat

    active_return: FiniteFloat

    beta: FiniteFloat | None = None

    correlation: FiniteFloat | None = None

    tracking_error: FiniteFloat | None = None

    information_ratio: FiniteFloat | None = None

    outperforming_day_ratio: FiniteFloat = Field(
        ge=0,
        le=1,
    )

    rolling_relative_20: FiniteFloat | None = None

    rolling_relative_60: FiniteFloat | None = None


class PeerHistoryPoint(CompetitorBaseModel):

    date: date

    normalized_prices: dict[str, FiniteFloat]

    peer_index: FiniteFloat

    relative_index: FiniteFloat

    rolling_relative_20: FiniteFloat | None = None

    rolling_relative_60: FiniteFloat | None = None


class MarketPeerEvidence(CompetitorBaseModel):

    ticker: str

    first_observation: date

    last_observation: date

    observations: int = Field(ge=2)

    price_type: MarketPriceType

    series_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    source_name: str = "Validated local market dataset"

    independently_verified: bool = False


class MarketPeerResponse(CompetitorBaseModel):

    request: MarketPeerRequest

    status: CompetitorStatus

    companies: list[PeerPerformance] = Field(
        default_factory=list
    )

    benchmark: PeerPerformance | None = None

    relative: RelativePerformance | None = None

    peer_weights: dict[str, FiniteFloat] = Field(
        default_factory=dict
    )

    rankings: dict[str, dict[str, int]] = Field(
        default_factory=dict
    )

    evidence: list[MarketPeerEvidence] = Field(
        default_factory=list
    )

    history: list[PeerHistoryPoint] = Field(
        default_factory=list
    )

    common_observations: int = Field(
        default=0,
        ge=0,
    )

    dropped_observations: dict[str, int] = Field(
        default_factory=dict
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=lambda: list(
            COMPETITOR_LIMITATIONS
        )
    )

    latency_ms: FiniteFloat = Field(
        default=0,
        ge=0,
    )

    version: str = COMPETITOR_VERSION

    @model_validator(mode="after")
    def validate_response(self):

        scope = {
            self.request.target,
            *self.request.peers,
        }

        accepted = self.status in {
            CompetitorStatus.SUCCESS,
            CompetitorStatus.PARTIAL,
        }

        if not accepted:

            if (
                self.companies
                or self.benchmark is not None
                or self.relative is not None
                or self.peer_weights
                or self.rankings
                or self.evidence
                or self.history
                or self.common_observations
                or self.dropped_observations
            ):

                raise ValueError(
                    "Unaccepted result contains market data"
                )

            return self

        if self.benchmark is None or self.relative is None:

            raise ValueError(
                "Missing peer benchmark results"
            )

        if self.benchmark.ticker != "PEER_BENCHMARK":

            raise ValueError("Invalid benchmark identity")

        companies = [
            item.ticker for item in self.companies
        ]

        if (
            set(companies) != scope
            or len(companies) != len(scope)
        ):

            raise ValueError("Company scope mismatch")

        if set(self.peer_weights) != set(
            self.request.peers
        ):

            raise ValueError("Invalid peer weight scope")

        expected_weight = 1 / len(self.request.peers)

        for weight in self.peer_weights.values():

            if abs(weight - expected_weight) > 1e-10:

                raise ValueError(
                    "Invalid equal-weight benchmark"
                )

        if self.common_observations < 2:

            raise ValueError(
                "Insufficient common observations"
            )

        evidence_tickers = [
            item.ticker for item in self.evidence
        ]

        if (
            set(evidence_tickers) != scope
            or len(evidence_tickers) != len(scope)
        ):

            raise ValueError("Invalid evidence coverage")

        for item in self.evidence:

            if not (
                self.request.start_date
                <= item.first_observation
                <= item.last_observation
                <= self.request.end_date
                <= self.request.as_of
            ):

                raise ValueError("Evidence cutoff violation")

            if item.observations != self.common_observations:

                raise ValueError("Evidence count mismatch")

            if item.price_type != self.request.price_type:

                raise ValueError("Price basis mismatch")

        if set(self.dropped_observations) != scope:

            raise ValueError("Missing alignment statistics")

        if any(
            value < 0
            for value in self.dropped_observations.values()
        ):

            raise ValueError("Invalid dropped observations")

        allowed_rankings = {
            "cumulative_return",
            "annualized_volatility",
            "sharpe_ratio",
            "maximum_drawdown",
        }

        for metric, ranks in self.rankings.items():

            if metric not in allowed_rankings:

                raise ValueError("Unexpected ranking")

            if set(ranks) != scope:

                raise ValueError("Ranking scope mismatch")

            if any(
                rank < 1 or rank > len(scope)
                for rank in ranks.values()
            ):

                raise ValueError("Invalid ranking")

        if self.request.include_history:

            if len(self.history) != self.common_observations:

                raise ValueError("Incomplete market history")

        elif self.history:

            raise ValueError("Unexpected market history")

        previous = None

        for item in self.history:

            if not (
                self.request.start_date
                <= item.date
                <= self.request.end_date
            ):

                raise ValueError("History cutoff violation")

            if previous is not None and item.date <= previous:

                raise ValueError("Unordered market history")

            if set(item.normalized_prices) != scope:

                raise ValueError("History scope violation")

            if (
                item.peer_index <= 0
                or item.relative_index <= 0
                or any(
                    value <= 0
                    for value in item.normalized_prices.values()
                )
            ):

                raise ValueError("Invalid normalized prices")

            previous = item.date

        return self
