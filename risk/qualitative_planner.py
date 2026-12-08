from dataclasses import dataclass
from datetime import date

from risk.taxonomy import RiskCategory

from risk.qualitative_settings import (
    QUALITATIVE_CATEGORIES,
    MAX_QUALITATIVE_TASKS,
)


RISK_TOPICS = {

    RiskCategory.OPERATIONAL: (
        "business operations, execution challenges, "
        "workforce dependencies and business disruption"
    ),

    RiskCategory.COMPETITIVE: (
        "market competition, pricing pressure, "
        "competitive positioning and customer retention"
    ),

    RiskCategory.REGULATORY: (
        "regulatory compliance, export controls, "
        "government restrictions and litigation"
    ),

    RiskCategory.SUPPLY_CHAIN: (
        "supplier concentration, manufacturing capacity, "
        "component shortages and third-party dependencies"
    ),

    RiskCategory.TECHNOLOGY: (
        "technological obsolescence, product development, "
        "cybersecurity, data security and infrastructure"
    ),
}


@dataclass(frozen=True)
class QualitativeRiskTask:

    task_id: str

    ticker: str

    category: RiskCategory

    question: str

    start_date: date

    end_date: date


class QualitativeRiskPlanner:

    def plan(self, request):

        if not request.include_qualitative:
            return []

        categories = [
            category
            for category in request.categories
            if category in QUALITATIVE_CATEGORIES
        ]

        tasks = []

        # Category-first ordering distributes a limited
        # execution budget across companies.

        for category in categories:

            for ticker in request.tickers:

                question = (
                    f"What risks related to "
                    f"{RISK_TOPICS[category]} "
                    f"does {ticker} disclose in its SEC "
                    f"10-K or 10-Q filings? "
                    f"Preserve whether the disclosure "
                    f"describes a potential exposure "
                    f"or an actual event. "
                    f"Use only supported filing evidence."
                )

                tasks.append(
                    QualitativeRiskTask(
                        task_id=(
                            f"{ticker}:{category.value}"
                        ),
                        ticker=ticker,
                        category=category,
                        question=question,
                        start_date=request.start_date,
                        end_date=min(
                            request.end_date,
                            request.as_of,
                        ),
                    )
                )

        if len(tasks) > MAX_QUALITATIVE_TASKS:

            raise ValueError(
                "Qualitative task limit exceeded"
            )

        return tasks
