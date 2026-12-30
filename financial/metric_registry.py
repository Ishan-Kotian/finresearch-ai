import re

from financial.metric_schemas import (
    FinancialMetricDefinition,
    FinancialStatement,
    MetricPeriodType,
)


IS = FinancialStatement.INCOME_STATEMENT

BS = FinancialStatement.BALANCE_SHEET

CF = FinancialStatement.CASH_FLOW

DURATION = MetricPeriodType.DURATION

INSTANT = MetricPeriodType.INSTANT


# Not an XBRL tag. Marks gross profit calculated by pipelines.prepare for
# companies, such as Alphabet, that file no gross profit line.
CALCULATED_GROSS_PROFIT = "RevenueLessCostOfRevenue"


def define(
    metric,
    display_name,
    description,
    statement,
    period_type,
    concepts,
    aliases,
    unit="USD",
    nonnegative=False,
):

    return FinancialMetricDefinition(
        metric=metric,
        display_name=display_name,
        description=description,
        statement=statement,
        period_type=period_type,
        concepts=tuple(concepts),
        aliases=tuple(aliases),
        unit=unit,
        nonnegative=nonnegative,
    )


METRIC_REGISTRY = {

    "revenue": define(
        "revenue",
        "Revenue",
        "Reported consolidated revenue.",
        IS,
        DURATION,
        [
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues",
        ],
        [
            "revenue",
            "revenues",
            "net sales",
            "total revenue",
            "sales",
        ],
    ),

    "gross_profit": define(
        "gross_profit",
        "Gross Profit",
        "Revenue less reported cost of revenue.",
        IS,
        DURATION,
        ["GrossProfit", CALCULATED_GROSS_PROFIT],
        ["gross profit", "gross earnings"],
    ),

    "operating_income": define(
        "operating_income",
        "Operating Income",
        "Reported income or loss from operations.",
        IS,
        DURATION,
        ["OperatingIncomeLoss"],
        [
            "operating income",
            "operating profit",
            "income from operations",
        ],
    ),

    "net_income": define(
        "net_income",
        "Net Income",
        "Reported net income or loss.",
        IS,
        DURATION,
        ["NetIncomeLoss"],
        ["net income", "net profit", "net earnings"],
    ),

    "eps_diluted": define(
        "eps_diluted",
        "Diluted Earnings Per Share",
        "Reported diluted earnings per share.",
        IS,
        DURATION,
        ["EarningsPerShareDiluted"],
        [
            "diluted eps",
            "diluted earnings per share",
        ],
        unit="USD/shares",
    ),

    "rd_expense": define(
        "rd_expense",
        "Research and Development Expense",
        "Reported research and development expenses.",
        IS,
        DURATION,
        ["ResearchAndDevelopmentExpense"],
        [
            "r&d",
            "r&d expense",
            "research and development",
            "research and development expense",
        ],
        nonnegative=True,
    ),

    "operating_cash_flow": define(
        "operating_cash_flow",
        "Operating Cash Flow",
        "Net cash provided by or used in operations.",
        CF,
        DURATION,
        ["NetCashProvidedByUsedInOperatingActivities"],
        [
            "operating cash flow",
            "cash flow from operations",
            "ocf",
        ],
    ),

    "capital_expenditure": define(
        "capital_expenditure",
        "Capital Expenditure",
        "Cash payments to acquire property, plant and equipment. "
        "Some companies report these together with intangible assets.",
        CF,
        DURATION,
        [
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "PaymentsToAcquireProductiveAssets",
        ],
        [
            "capex",
            "capital expenditure",
            "capital expenditures",
        ],
        nonnegative=True,
    ),

    "total_assets": define(
        "total_assets",
        "Total Assets",
        "Reported assets at a balance-sheet date.",
        BS,
        INSTANT,
        ["Assets"],
        ["assets", "total assets"],
        nonnegative=True,
    ),

    "total_liabilities": define(
        "total_liabilities",
        "Total Liabilities",
        "Reported liabilities at a balance-sheet date.",
        BS,
        INSTANT,
        ["Liabilities"],
        ["liabilities", "total liabilities"],
        nonnegative=True,
    ),

    "shareholders_equity": define(
        "shareholders_equity",
        "Shareholders Equity",
        "Reported stockholders equity.",
        BS,
        INSTANT,
        ["StockholdersEquity"],
        [
            "equity",
            "shareholders equity",
            "stockholders equity",
            "shareholder equity",
        ],
    ),

    "cash_equivalents": define(
        "cash_equivalents",
        "Cash and Cash Equivalents",
        "Reported cash and cash equivalents.",
        BS,
        INSTANT,
        ["CashAndCashEquivalentsAtCarryingValue"],
        [
            "cash",
            "cash equivalents",
            "cash and cash equivalents",
        ],
        nonnegative=True,
    ),
}


def normalize_name(value):

    if not isinstance(value, str):
        raise TypeError("Metric name must be a string")

    value = value.casefold().strip()

    value = re.sub(r"[_-]+", " ", value)

    value = re.sub(r"['’]", "", value)

    return re.sub(r"\s+", " ", value)


def build_alias_index():

    index = {}

    for metric, definition in METRIC_REGISTRY.items():

        names = [
            metric,
            definition.display_name,
            *definition.aliases,
        ]

        for name in names:

            normalized = normalize_name(name)

            if (
                normalized in index
                and index[normalized] != metric
            ):

                raise ValueError(
                    f"Conflicting metric alias: {name}"
                )

            index[normalized] = metric

    return index


ALIAS_INDEX = build_alias_index()


def resolve_metric(name):

    normalized = normalize_name(name)

    if normalized not in ALIAS_INDEX:

        raise ValueError(
            f"Unsupported financial metric: {name}"
        )

    return ALIAS_INDEX[normalized]


def get_metric(name):

    return METRIC_REGISTRY[
        resolve_metric(name)
    ]


def get_metric_by_concept(concept):

    matches = [

        definition

        for definition in METRIC_REGISTRY.values()

        if concept in definition.concepts
    ]

    if len(matches) != 1:

        raise ValueError(
            f"Unknown or ambiguous XBRL concept: {concept}"
        )

    return matches[0]


def list_metrics(statement=None):

    definitions = list(
        METRIC_REGISTRY.values()
    )

    if statement is not None:

        statement = FinancialStatement(statement)

        definitions = [

            definition

            for definition in definitions

            if definition.statement == statement
        ]

    return definitions
