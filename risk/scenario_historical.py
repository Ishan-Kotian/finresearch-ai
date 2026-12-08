from decimal import Decimal

from market.schemas import (
    MarketHistoryRequest,
    MarketStatus,
)

from risk.market_engine import MarketRiskEngine

from risk.scenario_schemas import (
    PortfolioScenarioRequest,
)

from risk.scenario_calculations import (
    calculate_portfolio_stress,
)


class HistoricalShockEngine:

    def __init__(self, market_engine=None):

        self.market_engine = (
            market_engine
            if market_engine is not None
            else MarketRiskEngine()
        )

    def replay(
        self,
        weights,
        initial_value,
        start_date,
        end_date,
        as_of,
    ):

        weights = {
            ticker: Decimal(str(weight))
            for ticker, weight in weights.items()
        }

        initial_value = Decimal(str(initial_value))

        PortfolioScenarioRequest(
            initial_value=initial_value,
            weights=weights,
            shocks={
                ticker: Decimal("0")
                for ticker in weights
            },
        )

        shocks = {}

        sources = []

        common_dates = None

        for ticker in weights:

            request = MarketHistoryRequest(
                ticker=ticker,
                start_date=start_date,
                end_date=end_date,
                as_of=as_of,
                price_type="adj_close",
            )

            history = (
                self.market_engine.store.retrieve(
                    request
                )
            )

            if history.status not in {
                MarketStatus.SUCCESS,
                MarketStatus.PARTIAL,
            }:
                raise ValueError(
                    "Historical data unavailable"
                )

            self.market_engine.validate_history(
                history,
                request,
            )

            dates = [
                row.date
                for row in history.observations
            ]

            audit = (
                self.market_engine.calendar_validator.audit(
                    observed_dates=dates,
                    start_date=start_date,
                    end_date=end_date,
                )
            )

            if not audit.complete:
                raise ValueError(
                    "Incomplete historical calendar"
                )

            if len(dates) < 2:
                raise ValueError(
                    "Insufficient historical observations"
                )

            if common_dates is None:
                common_dates = dates

            elif common_dates != dates:
                raise ValueError(
                    "Historical observations are misaligned"
                )

            first = Decimal(
                str(history.observations[0].adj_close)
            )

            last = Decimal(
                str(history.observations[-1].adj_close)
            )

            shocks[ticker] = (
                last / first - Decimal("1")
            )

            sources.append({
                "ticker": ticker,
                "first_observation": dates[0].isoformat(),
                "last_observation": dates[-1].isoformat(),
                "observations": len(dates),
                "first_adjusted_price": str(first),
                "last_adjusted_price": str(last),
                "historical_return": str(shocks[ticker]),
                "dataset_sha256": (
                    self.market_engine.artifact_hash
                ),
            })

        result = calculate_portfolio_stress(
            PortfolioScenarioRequest(
                initial_value=initial_value,
                weights=weights,
                shocks=shocks,
            )
        )

        payload = result.model_dump(mode="json")

        payload["scenario_type"] = "historical_replay"

        payload["sources"] = sources

        payload["as_of"] = as_of.isoformat()

        payload["limitations"] = [
            "Historical replay is not a forecast.",
            "Initial weights are held without rebalancing.",
            "Returns begin at the first observed close.",
            "Adjusted prices are retrospective.",
            "This is not a point-in-time vendor snapshot.",
        ]

        return payload
