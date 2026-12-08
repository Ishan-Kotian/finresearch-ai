from agents.risk_schemas import (
    RiskIntent,
    ASSESSMENT_INTENTS,
)

from risk.schemas import RiskResearchRequest

from risk.taxonomy import RiskCategory

from risk.unified_settings import DOMAIN_CATEGORIES

from risk.scenario_schemas import (
    FinancialScenarioRequest,
    PortfolioScenarioRequest,
)


def select_engine(intent):

    if intent in ASSESSMENT_INTENTS:
        return "unified_risk"

    mapping = {
        RiskIntent.FINANCIAL_STRESS:
            "financial_stress",

        RiskIntent.PORTFOLIO_STRESS:
            "portfolio_stress",

        RiskIntent.HISTORICAL_REPLAY:
            "historical_replay",
    }

    return mapping[intent]


def build_assessment_request(request):

    domains = {
        RiskIntent.FINANCIAL: ["financial"],
        RiskIntent.MARKET: ["market"],
        RiskIntent.QUALITATIVE: ["qualitative"],
        RiskIntent.COMPREHENSIVE: [
            "financial",
            "market",
            "qualitative",
        ],
    }[request.intent]

    include_qualitative = (
        request.include_qualitative
        and "qualitative" in domains
    )

    categories = set()

    for domain in domains:

        if (
            domain == "qualitative"
            and not include_qualitative
        ):
            continue

        categories.update(
            DOMAIN_CATEGORIES[domain]
        )

    return RiskResearchRequest(
        question=request.question,
        tickers=request.tickers,
        as_of=request.as_of,
        start_date=request.start_date,
        end_date=request.end_date,
        fiscal_year=request.fiscal_year,
        categories=[
            category
            for category in RiskCategory
            if category in categories
        ],
        include_qualitative=include_qualitative,
    )


def build_financial_scenario_request(request):

    return FinancialScenarioRequest(
        ticker=request.tickers[0],
        fiscal_year=request.fiscal_year,
        as_of=request.as_of,
        assumptions=request.assumptions,
    )


def build_portfolio_request(request):

    return PortfolioScenarioRequest(
        initial_value=request.portfolio_value,
        weights=request.weights,
        shocks=request.shocks,
    )
