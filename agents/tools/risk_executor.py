from agents.tools.risk_router import (
    build_assessment_request,
    build_financial_scenario_request,
    build_portfolio_request,
)


class RiskExecutor:

    def __init__(
        self,
        unified_engine=None,
        scenario_engine=None,
        historical_engine=None,
    ):

        self.unified_engine = unified_engine

        self.scenario_engine = scenario_engine

        self.historical_engine = historical_engine

    def execute(self, engine_name, request):

        if engine_name == "unified_risk":

            if self.unified_engine is None:

                from risk.unified_engine import (
                    UnifiedRiskEngine,
                )

                self.unified_engine = UnifiedRiskEngine()

            return self.unified_engine.analyze(
                build_assessment_request(request)
            )

        if engine_name == "financial_stress":

            if self.scenario_engine is None:

                from risk.scenario_engine import (
                    FinancialScenarioEngine,
                )

                self.scenario_engine = (
                    FinancialScenarioEngine()
                )

            return self.scenario_engine.analyze(
                build_financial_scenario_request(
                    request
                )
            )

        if engine_name == "portfolio_stress":

            from risk.scenario_calculations import (
                calculate_portfolio_stress,
            )

            return calculate_portfolio_stress(
                build_portfolio_request(request)
            )

        if engine_name == "historical_replay":

            if self.historical_engine is None:

                from risk.scenario_historical import (
                    HistoricalShockEngine,
                )

                self.historical_engine = (
                    HistoricalShockEngine()
                )

            return self.historical_engine.replay(
                weights=request.weights,
                initial_value=request.portfolio_value,
                start_date=request.start_date,
                end_date=request.end_date,
                as_of=request.as_of,
            )

        raise ValueError("Unauthorized risk engine")
