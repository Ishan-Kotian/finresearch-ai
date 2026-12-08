from dataclasses import dataclass

from types import MappingProxyType

from competitor.taxonomy import (
    RankingDirection as R,
)

from financial.metric_registry import (
    METRIC_REGISTRY,
)


@dataclass(frozen=True)
class CompetitorMetric:

    name: str

    label: str

    unit: str

    inputs: tuple[str, ...]

    formula: str

    ranking: R

    requires_prior_year: bool = False


def metric(
    name,
    label,
    unit,
    inputs,
    formula,
    ranking=R.HIGHER,
    requires_prior_year=False,
):

    return CompetitorMetric(
        name=name,
        label=label,
        unit=unit,
        inputs=tuple(inputs),
        formula=formula,
        ranking=ranking,
        requires_prior_year=requires_prior_year,
    )


METRICS = [

    metric(
        "revenue",
        "Revenue",
        "USD",
        ["revenue"],
        "revenue",
    ),

    metric(
        "operating_income",
        "Operating Income",
        "USD",
        ["operating_income"],
        "operating_income",
    ),

    metric(
        "net_income",
        "Net Income",
        "USD",
        ["net_income"],
        "net_income",
    ),

    metric(
        "gross_margin",
        "Gross Margin",
        "ratio",
        ["gross_profit", "revenue"],
        "gross_profit / revenue",
    ),

    metric(
        "operating_margin",
        "Operating Margin",
        "ratio",
        ["operating_income", "revenue"],
        "operating_income / revenue",
    ),

    metric(
        "net_profit_margin",
        "Net Profit Margin",
        "ratio",
        ["net_income", "revenue"],
        "net_income / revenue",
    ),

    metric(
        "revenue_growth",
        "Revenue Growth",
        "ratio",
        ["revenue"],
        "(revenue - prior_revenue) / prior_revenue",
        requires_prior_year=True,
    ),

    metric(
        "net_income_growth",
        "Net Income Growth",
        "ratio",
        ["net_income"],
        "(net_income - prior_net_income) / prior_net_income",
        requires_prior_year=True,
    ),

    metric(
        "rd_intensity",
        "R&D Intensity",
        "ratio",
        ["rd_expense", "revenue"],
        "rd_expense / revenue",
        ranking=R.NONE,
    ),

    metric(
        "operating_cash_flow_margin",
        "Operating Cash Flow Margin",
        "ratio",
        ["operating_cash_flow", "revenue"],
        "operating_cash_flow / revenue",
    ),

    metric(
        "free_cash_flow",
        "Free Cash Flow",
        "USD",
        [
            "operating_cash_flow",
            "capital_expenditure",
        ],
        "operating_cash_flow - capital_expenditure",
    ),

    metric(
        "free_cash_flow_margin",
        "Free Cash Flow Margin",
        "ratio",
        [
            "operating_cash_flow",
            "capital_expenditure",
            "revenue",
        ],
        "(operating_cash_flow - capital_expenditure) / revenue",
    ),

    metric(
        "liabilities_to_assets",
        "Liabilities to Assets",
        "ratio",
        ["total_liabilities", "total_assets"],
        "total_liabilities / total_assets",
        ranking=R.NONE,
    ),

    metric(
        "cash_to_assets",
        "Cash to Assets",
        "ratio",
        ["cash_equivalents", "total_assets"],
        "cash_equivalents / total_assets",
        ranking=R.NONE,
    ),

    metric(
        "return_on_assets",
        "Return on Average Assets",
        "ratio",
        ["net_income", "total_assets"],
        "net_income / average(current_assets_total, prior_assets_total)",
        requires_prior_year=True,
    ),
]


COMPETITOR_METRICS = MappingProxyType({
    item.name: item
    for item in METRICS
})


def get_competitor_metric(name):

    if name not in COMPETITOR_METRICS:
        raise ValueError(
            f"Unsupported competitor metric: {name}"
        )

    return COMPETITOR_METRICS[name]


def audit_metrics():

    if len(METRICS) != len(COMPETITOR_METRICS):
        raise ValueError("Duplicate metric definitions")

    for item in METRICS:

        if not set(item.inputs).issubset(
            METRIC_REGISTRY
        ):
            raise ValueError(
                f"Unknown financial input: {item.name}"
            )

        if item.unit not in {"USD", "ratio"}:
            raise ValueError("Unsupported metric unit")

    return {
        "metrics": len(COMPETITOR_METRICS),
        "rankable_metrics": sum(
            item.ranking != R.NONE
            for item in METRICS
        ),
        "prior_year_metrics": sum(
            item.requires_prior_year
            for item in METRICS
        ),
    }


audit_metrics()
