from pydantic import BaseModel, Field
from typing import Any

from market.history_store import HistoricalMarketStore

from market.analytics_engine import MarketAnalyticsEngine

from market.technical_engine import TechnicalIndicatorEngine

from market.comparison_engine import MarketComparisonEngine


class ProjectedMarketResponse(BaseModel):

    status: str

    warnings: list[str] = Field(default_factory=list)

    limitations: list[str] = Field(default_factory=list)

    payload: dict[str, Any] = Field(default_factory=dict)


def project_response(response, fields):

    data = response.model_dump(mode="python")

    status = data["status"]

    status = getattr(status, "value", status)

    common_fields = {
        "request",
        "first_observation",
        "last_observation",
        "common_observations",
        "return_observations",
        "dropped_observations",
    }

    selected_fields = common_fields | set(fields)

    payload = {
        key: value
        for key, value in data.items()
        if key in selected_fields
    }

    return ProjectedMarketResponse(
        status=status,
        warnings=data.get("warnings", []),
        limitations=data.get("limitations", []),
        payload=payload,
    )


class MarketToolHandlers:

    def __init__(self, store=None):

        self.store = (
            store
            if store is not None
            else HistoricalMarketStore.from_parquet()
        )

        self.analytics = MarketAnalyticsEngine(
            store=self.store
        )

        self.technical = TechnicalIndicatorEngine(
            store=self.store
        )

        self.comparison = MarketComparisonEngine(
            store=self.store
        )

    def get_market_history(self, request):

        return self.store.retrieve(request)

    def calculate_market_performance(self, request):

        return self.analytics.analyze(request)

    def get_technical_indicators(self, request):

        return self.technical.analyze(request)

    def compare_market_performance(self, request):

        result = self.comparison.analyze(request)

        return project_response(
            result,
            {"company_statistics"},
        )

    def calculate_correlation_matrix(self, request):

        result = self.comparison.analyze(request)

        return project_response(
            result,
            {
                "correlation_matrix",
                "covariance_matrix",
            },
        )

    def analyze_portfolio_risk(self, request):

        result = self.comparison.analyze(request)

        return project_response(
            result,
            {"portfolio"},
        )

    def calculate_relative_performance(self, request):

        result = self.comparison.analyze(request)

        projected = project_response(
            result,
            {"company_statistics"},
        )

        if projected.status in {"success", "partial"}:

            rows = projected.payload.get(
                "company_statistics", []
            )

            fields = {
                "ticker",
                "beta",
                "relative_return",
                "tracking_error",
                "information_ratio",
            }

            projected.payload["company_statistics"] = [

                {
                    key: value
                    for key, value in row.items()
                    if key in fields
                }

                for row in rows
            ]

        return projected
