from risk.financial_engine import (
    FinancialRiskEngine,
    make_evidence,
)

from risk.schemas import RiskResearchRequest

from risk.scenario_schemas import (
    FinancialBaseline,
    FinancialScenarioRequest,
    FinancialScenarioResponse,
    ScenarioAssumptions,
)

from risk.scenario_calculations import (
    calculate_financial_stress,
)

from risk.scenario_settings import (
    SCENARIO_PRESETS,
)


def get_scenario(name):

    if name not in SCENARIO_PRESETS:
        raise ValueError("Unknown scenario")

    return ScenarioAssumptions(
        name=name,
        **SCENARIO_PRESETS[name],
    )


class FinancialScenarioEngine:

    def __init__(self, financial_engine=None):

        self.financial_engine = (
            financial_engine
            if financial_engine is not None
            else FinancialRiskEngine()
        )

    def analyze(self, request):

        request = FinancialScenarioRequest.model_validate(
            request.model_dump()
        )

        warnings = []

        try:

            period_request = RiskResearchRequest(
                question="Resolve scenario baseline",
                tickers=[request.ticker],
                fiscal_year=request.fiscal_year,
                start_date=request.as_of,
                end_date=request.as_of,
                as_of=request.as_of,
                categories=["profitability"],
                include_qualitative=False,
            )

            period, _ = (
                self.financial_engine.resolve_periods(
                    request.ticker,
                    period_request,
                )
            )

            if period is None:

                return FinancialScenarioResponse(
                    request=request,
                    status="unavailable",
                    warnings=[
                        "Requested fiscal period unavailable"
                    ],
                )

            values = {}

            evidence = []

            for metric in (
                "revenue",
                "operating_income",
                "current_assets",
                "current_liabilities",
            ):

                source, warning = (
                    self.financial_engine.retrieve_fact(
                        request.ticker,
                        metric,
                        period,
                        request.as_of,
                    )
                )

                if warning:
                    warnings.append(warning)

                if source is None:
                    values[metric] = None
                    continue

                if (
                    source.ticker != request.ticker
                    or source.metric != metric
                    or source.end_date != period.end_date
                    or source.filed_date > request.as_of
                    or source.filed_date < source.end_date
                    or source.unit != "USD"
                ):
                    raise ValueError(
                        "Scenario baseline integrity violation"
                    )

                values[metric] = source.value

                evidence.append(
                    make_evidence(source)
                )

            if (
                values["revenue"] is None
                or values["operating_income"] is None
                or values["revenue"] <= 0
            ):

                return FinancialScenarioResponse(
                    request=request,
                    status="unavailable",
                    warnings=warnings + [
                        "Required operating baseline unavailable"
                    ],
                )

            if (
                values["current_assets"] is not None
                and values["current_assets"] < 0
            ):
                raise ValueError(
                    "Invalid current assets"
                )

            if (
                values["current_liabilities"] is not None
                and values["current_liabilities"] <= 0
            ):

                values["current_liabilities"] = None

                warnings.append(
                    "Current ratio denominator unavailable"
                )

                evidence = [
                    item for item in evidence
                    if item.metadata.get("metric")
                    != "current_liabilities"
                ]

            baseline = FinancialBaseline(**values)

            impact = calculate_financial_stress(
                baseline,
                request.assumptions,
            )

            complete = (
                impact.stressed_current_ratio is not None
                and impact.operating_income_change_pct
                is not None
                and impact.stressed_operating_margin
                is not None
            )

            return FinancialScenarioResponse(
                request=request,
                status=(
                    "success"
                    if complete else "partial"
                ),
                baseline=baseline,
                impact=impact,
                evidence=evidence,
                warnings=list(
                    dict.fromkeys(warnings)
                ),
            )

        except ValueError:

            return FinancialScenarioResponse(
                request=request,
                status="blocked",
                warnings=[
                    "Scenario baseline validation failed"
                ],
            )

        except Exception as error:

            return FinancialScenarioResponse(
                request=request,
                status="failed",
                warnings=[
                    f"Scenario execution failed: "
                    f"{type(error).__name__}"
                ],
            )
