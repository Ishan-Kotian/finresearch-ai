from competitor.qualitative_taxonomy import (
    CompetitiveDimension,
)

from competitor.qualitative_schemas import (
    CompetitiveResearchTask,
)


QUESTION_TEMPLATES = {

    CompetitiveDimension.COMPETITIVE_ADVANTAGES:

        "What competitive advantages or business strengths "
        "does {ticker} explicitly disclose in its SEC filings?",

    CompetitiveDimension.PRODUCT_DIFFERENTIATION:

        "What product or technology differentiation "
        "does {ticker} disclose in its SEC filings?",

    CompetitiveDimension.COMPETITOR_MENTIONS:

        "Which competitors or categories of competitors "
        "does {ticker} explicitly identify in its SEC filings?",

    CompetitiveDimension.BUSINESS_STRATEGY:

        "What business strategy and strategic priorities "
        "does {ticker} disclose in its SEC filings?",

    CompetitiveDimension.GROWTH_OPPORTUNITIES:

        "What growth opportunities or expansion opportunities "
        "does {ticker} disclose in its SEC filings?",

    CompetitiveDimension.COMPETITIVE_THREATS:

        "What competitive threats and competitive pressures "
        "does {ticker} disclose in its SEC filings?",

    CompetitiveDimension.BARRIERS_TO_ENTRY:

        "What barriers to entry or structural competitive "
        "advantages does {ticker} explicitly disclose?",

    CompetitiveDimension.ECOSYSTEM_STRENGTH:

        "What platform ecosystem, partnerships or developer "
        "network advantages does {ticker} disclose?",

    CompetitiveDimension.INNOVATION_STRATEGY:

        "What research, development and innovation strategy "
        "does {ticker} disclose in its SEC filings?",

    CompetitiveDimension.BUSINESS_WEAKNESSES:

        "What internal business limitations or competitive "
        "vulnerabilities does {ticker} disclose?",
}


def build_research_plan(request):

    tasks = []

    # Dimension-first scheduling provides more balanced
    # company coverage under a restricted task budget.

    for dimension in request.dimensions:

        for ticker in request.tickers:

            question = QUESTION_TEMPLATES[
                dimension
            ].format(ticker=ticker)

            tasks.append(

                CompetitiveResearchTask(

                    task_id=f"T{len(tasks) + 1:04d}",

                    ticker=ticker,

                    dimension=dimension,

                    question=question,
                )
            )

    return tasks
