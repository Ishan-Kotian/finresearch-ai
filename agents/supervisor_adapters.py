"""Runs each specialist and turns its answer into findings with sources."""

import logging
import time
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path

from agents.competitor_schemas import CompetitorSecurityContext
from agents.market_evidence import format_value
from agents.market_schemas import MarketResearchRequest
from agents.news_schemas import NewsAgentRequest
from agents.risk_context import RiskResearchContext
from agents.schemas import AgentName, AgentResearchRequest
from agents.sec_schemas import SECResearchRequest
from agents.supervisor_schemas import (
    Evidence,
    Finding,
    TaskOutcome,
    TaskStatus,
)
from financial.metric_registry import (
    CALCULATED_GROSS_PROFIT,
    METRIC_REGISTRY,
)


logger = logging.getLogger(__name__)

ACCEPTED = {"success", "partial"}

STATUS_MAP = {
    "blocked": TaskStatus.BLOCKED,
    "failed": TaskStatus.FAILED,
    "error": TaskStatus.FAILED,
    "unavailable": TaskStatus.UNAVAILABLE,
}

DERIVED_LABELS = {
    "gross_margin": "gross margin",
    "operating_margin": "operating margin",
    "net_profit_margin": "net profit margin",
    "free_cash_flow": "free cash flow",
    "rd_intensity": "R&D as a share of revenue",
    "return_on_assets": "return on assets",
    "return_on_equity": "return on equity",
    "historical_var": "historical value at risk",
}


def as_text(value):
    return str(getattr(value, "value", value))


def to_decimal(value):
    if value is None:
        return None
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def to_date(value):
    if value is None or isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def normalize(value, unit):
    """Store percentages as ratios, so specialists can be compared.

    The statement engine reports 25 with unit "%". The peer engine
    reports 0.25 with unit "ratio".
    """
    if value is not None and unit in {"%", "percent"}:
        return value / 100, "ratio"
    return value, unit


def format_amount(value, unit):
    if unit == "ratio":
        return f"{value:.1%}"
    if unit == "USD/shares":
        return f"${value:,.2f} per share"
    if unit == "USD":
        size = abs(value)
        sign = "-" if value < 0 else ""
        for limit, name in (
            (Decimal("1e12"), "trillion"),
            (Decimal("1e9"), "billion"),
            (Decimal("1e6"), "million"),
        ):
            if size >= limit:
                # Halves round up, as filings and readers expect.
                shown = (size / limit).quantize(
                    Decimal("0.01"), rounding=ROUND_HALF_UP
                )
                return f"{sign}${shown:,.2f} {name}"
        return f"{sign}${size:,.0f}"
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def metric_label(metric):
    if metric in DERIVED_LABELS:
        return DERIVED_LABELS[metric]
    if metric in METRIC_REGISTRY:
        name = METRIC_REGISTRY[metric].display_name
        return name if name.isupper() else name.lower()
    return metric.replace("_", " ")


class Collector:
    """Gathers one task's findings and the sources behind them."""

    def __init__(self, agent):
        self.agent = agent
        self.findings = []
        self.evidence = {}

    def add_evidence(self, **fields):
        item = Evidence(**fields)
        self.evidence.setdefault(item.key, item)
        return item.key

    def add_filing(self, source):
        """A financial fact taken from an SEC filing."""
        filed = to_date(source.get("filed_date"))
        return self.add_evidence(
            key=f"filing:{source['accession']}",
            source_type="sec_filing",
            label=(
                f"{source['ticker']} {source.get('form') or 'SEC filing'} "
                f"filed {filed}"
            ),
            ticker=source["ticker"],
            available_date=filed,
            url=source.get("source_url"),
        )

    def add_prices(self, ticker, start, end):
        return self.add_evidence(
            key=f"prices:{ticker}:{start}:{end}",
            source_type="market_prices",
            label=f"{ticker} daily prices, {start} to {end}",
            ticker=ticker,
            available_date=to_date(end),
        )

    def add(self, statement, evidence_keys, **fields):
        self.findings.append(
            Finding(
                agent=self.agent,
                statement=statement,
                evidence_keys=list(dict.fromkeys(evidence_keys)),
                **fields,
            )
        )


    def add_fiscal_figure(self, ticker, metric, value, unit, end, keys):
        """A full-year company figure."""
        text = format_amount(value, unit)
        self.add(
            f"{ticker} {metric_label(metric)}: {text} "
            f"(fiscal year ended {end}).",
            keys,
            ticker=ticker,
            metric=metric,
            value=value,
            period_end=end,
            row=metric,
            cell=text,
        )


# Financial


def _filing_keys(out, sources):
    return [out.add_filing(source) for source in sources or [] if source]


def _statement(out, data):
    request = data["request"]
    ticker = request["ticker"]
    end = to_date(request["end_date"])

    for item in (
        data["income_statement"]
        + data["balance_sheet"]
        + data["cash_flow_statement"]
    ):
        value = to_decimal(item.get("value"))
        if value is None:
            continue
        source = item.get("source")
        if source and source.get("xbrl_concept") == CALCULATED_GROSS_PROFIT:
            _calculated_gross_profit(out, ticker, end, value, source)
            continue
        out.add_fiscal_figure(
            ticker,
            item["metric"],
            value,
            item["unit"],
            end,
            _filing_keys(out, [source]),
        )

    _implied_liabilities(out, ticker, end, data["balance_sheet"])

    for item in data["derived_metrics"]:
        value, unit = normalize(to_decimal(item.get("value")), item["unit"])
        if value is None:
            continue
        out.add_fiscal_figure(
            ticker,
            item["metric"],
            value,
            unit,
            end,
            _filing_keys(out, item.get("sources")),
        )


def _calculated_gross_profit(out, ticker, end, value, source):
    """Alphabet files no gross profit line, so say how it was worked out."""
    text = format_amount(value, "USD")
    out.add(
        f"{ticker} gross profit: {text}, worked out as revenue minus cost "
        f"of revenue (fiscal year ended {end}).",
        _filing_keys(out, [source]),
        ticker=ticker,
        metric="gross_profit",
        value=value,
        period_end=end,
        row="gross_profit",
        cell=f"{text} (revenue minus cost of revenue)",
    )


def _implied_liabilities(out, ticker, end, balance_sheet):
    """AMD files no total. Assets minus equity gives the same amount."""
    items = {item["metric"]: item for item in balance_sheet}
    if to_decimal(items["total_liabilities"].get("value")) is not None:
        return
    assets, equity = items["total_assets"], items["shareholders_equity"]
    if assets.get("value") is None or equity.get("value") is None:
        return
    value = to_decimal(assets["value"]) - to_decimal(equity["value"])
    text = format_amount(value, "USD")
    out.add(
        f"{ticker} total liabilities: {text}, worked out as total assets "
        f"minus shareholders equity (fiscal year ended {end}).",
        _filing_keys(out, [assets.get("source"), equity.get("source")]),
        ticker=ticker,
        value=value,
        period_end=end,
        row="total_liabilities",
        cell=f"{text} (assets minus equity)",
    )


def _annual_growth(out, data):
    growth = to_decimal(data.get("growth_percent"))
    current = to_decimal(data.get("current_value"))
    previous = to_decimal(data.get("previous_value"))
    if growth is None or current is None or previous is None:
        return
    unit = data["unit"]
    sources = data["sources"]
    end = to_date(sources[0]["end_date"])
    direction = "grew" if growth >= 0 else "fell"
    out.add(
        f"{data['ticker']} {metric_label(data['metric'])} {direction} "
        f"{abs(growth) / 100:.1%} to {format_amount(current, unit)} in the "
        f"fiscal year ended {end}, from {format_amount(previous, unit)}.",
        _filing_keys(out, sources),
        ticker=data["ticker"],
        metric=f"{data['metric']}_growth",
        value=growth / 100,
        period_end=end,
        row=f"{data['metric']}_growth",
        cell=f"{growth / 100:.1%}",
    )


def _comparison(out, data):
    for company in data["companies"]:
        value, unit = normalize(
            to_decimal(company.get("value")), company["unit"]
        )
        if value is None:
            continue
        end = to_date(company["end_date"])
        out.add_fiscal_figure(
            company["ticker"],
            data["metric"],
            value,
            unit,
            end,
            _filing_keys(out, company.get("sources")),
        )


def _quarter_statement(quarter):
    request = quarter["request"]
    value = to_decimal(quarter.get("value"))
    if value is None:
        return None
    return (
        f"{request['ticker']} {metric_label(request['metric'])} was "
        f"{format_amount(value, quarter['unit'])} in fiscal "
        f"Q{request['quarter']} (ended {request['quarter_end']})."
    )


def _quarters(out, data):
    for quarter in data["quarters"]:
        statement = _quarter_statement(quarter)
        if statement:
            out.add(
                statement,
                _filing_keys(out, quarter.get("sources")),
                ticker=quarter["request"]["ticker"],
            )


def _quarterly_growth(out, data):
    growth = to_decimal(data.get("growth_percent"))
    if growth is None:
        return
    current = data["current_period"]
    previous = data["previous_period"]
    request = current["request"]
    basis = {
        "yoy": "from a year earlier",
        "qoq": "from the previous quarter",
    }.get(as_text(data.get("comparison")).lower(), "from the earlier period")
    out.add(
        f"{request['ticker']} {metric_label(request['metric'])} "
        f"{'grew' if growth >= 0 else 'fell'} {abs(growth) / 100:.1%} "
        f"{basis} to "
        f"{format_amount(to_decimal(current['value']), current['unit'])} in "
        f"fiscal Q{request['quarter']} (ended {request['quarter_end']}).",
        _filing_keys(
            out,
            (current.get("sources") or []) + (previous.get("sources") or []),
        ),
        ticker=request["ticker"],
    )


def _ttm(out, data):
    value = to_decimal(data.get("value"))
    if value is None:
        return
    sources = [
        source
        for quarter in data["quarters"]
        for source in quarter.get("sources") or []
    ]
    out.add(
        f"{data['ticker']} {metric_label(data['metric'])} was "
        f"{format_amount(value, data['unit'])} over the four quarters "
        f"ended {data['end_date']}.",
        _filing_keys(out, sources),
        ticker=data["ticker"],
    )


def _single_metric(out, data):
    selected = data.get("selected")
    if not selected:
        return
    value = to_decimal(selected["value"])
    start = selected.get("start_date")
    period = (
        f"from {start} to {selected['end_date']}"
        if start
        else f"on {selected['end_date']}"
    )
    out.add(
        f"{selected['ticker']} {metric_label(selected['metric'])} was "
        f"{format_amount(value, selected['unit'])} {period}.",
        _filing_keys(out, [selected]),
        ticker=selected["ticker"],
    )


def _reconciliation(out, data, execution):
    annual = to_decimal(data.get("annual_value"))
    total = to_decimal(data.get("quarterly_sum"))
    if annual is None or total is None:
        return
    unit = data.get("unit", "USD")
    ticker = execution.arguments["ticker"]
    metric = metric_label(execution.arguments["metric"])
    out.add(
        f"{ticker} FY{execution.arguments['fiscal_year']} {metric}: four "
        f"quarters add up to {format_amount(total, unit)}, against "
        f"{format_amount(annual, unit)} reported for the year "
        f"({as_text(data['status']).replace('_', ' ')}).",
        _filing_keys(out, collect_filings(data)),
        ticker=ticker,
    )


def collect_filings(data):
    from agents.financial_evidence import collect_sources

    return [
        source for source in collect_sources(data) if source.get("ticker")
    ]


FINANCIAL_READERS = {
    "get_financial_statement": _statement,
    "calculate_annual_growth": _annual_growth,
    "compare_companies": _comparison,
    "get_quarterly_financials": _quarters,
    "calculate_quarterly_growth": _quarterly_growth,
    "calculate_ttm": _ttm,
    "get_financial_metric": _single_metric,
}


def read_financial(response, out):
    for execution in response.executions:
        if execution.status not in ACCEPTED or not execution.data:
            continue
        if execution.tool_name == "reconcile_financials":
            _reconciliation(out, execution.data, execution)
        else:
            FINANCIAL_READERS[execution.tool_name](out, execution.data)
    return response.warnings, []


# Market


def _performance_statement(ticker, stats, start, end):
    text = (
        f"{ticker} returned "
        f"{format_value('cumulative_return', stats['cumulative_return'])} "
        f"from {start} to {end}, with a maximum drawdown of "
        f"{format_value('maximum_drawdown', stats['maximum_drawdown'])}"
    )
    volatility = stats.get("annualized_volatility")
    if volatility is not None:
        text += (
            " and annualized volatility of "
            f"{format_value('annualized_volatility', volatility)}"
        )
    return text + "."


def _add_performance(out, ticker, stats, start, end):
    out.add(
        _performance_statement(ticker, stats, start, end),
        [out.add_prices(ticker, start, end)],
        ticker=ticker,
        metric=f"price_return_from_{start}",
        value=to_decimal(round(stats["cumulative_return"], 6)),
        period_end=to_date(end),
    )


TECHNICAL_FIELDS = (
    ("rsi_14", "RSI (14)"),
    ("macd", "MACD"),
    ("sma_50", "50-day average"),
    ("sma_200", "200-day average"),
)


def read_market(response, out):
    execution = response.execution
    if execution is None or not execution.data:
        return response.warnings, response.limitations

    data = execution.data
    request = data.get("request", {})
    start = data.get("first_observation") or request.get("start_date")
    end = data.get("last_observation") or request.get("end_date")
    tickers = request.get("tickers") or [request.get("ticker")]

    if data.get("metrics"):
        _add_performance(out, tickers[0], data["metrics"], start, end)

    statistics = data.get("company_statistics") or []
    for item in statistics:
        if item.get("cumulative_return") is not None:
            _add_performance(out, item["ticker"], item, start, end)
        if item.get("beta") is not None and request.get("benchmark_ticker"):
            benchmark = request["benchmark_ticker"]
            if item["ticker"] != benchmark:
                text = (
                    f"{item['ticker']} had a beta of {item['beta']:.2f} "
                    f"against {benchmark} from {start} to {end}"
                )
                if item.get("relative_return") is not None:
                    text += (
                        ", and a relative return of "
                        f"{item['relative_return']:.2%}"
                    )
                out.add(
                    f"{text}.",
                    [
                        out.add_prices(item["ticker"], start, end),
                        out.add_prices(benchmark, start, end),
                    ],
                )

    matrix = data.get("correlation_matrix") or {}
    names = list(matrix)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            value = matrix[first].get(second)
            if value is None:
                continue
            out.add(
                f"{first} and {second} daily returns had a correlation of "
                f"{value:.2f} from {start} to {end}.",
                [
                    out.add_prices(first, start, end),
                    out.add_prices(second, start, end),
                ],
            )

    portfolio = data.get("portfolio")
    if portfolio:
        weights = ", ".join(
            f"{ticker} {weight:.0%}"
            for ticker, weight in portfolio["weights"].items()
        )
        text = (
            f"A hypothetical portfolio ({weights}) returned "
            f"{portfolio['cumulative_return']:.2%} from {start} to {end}, "
            "with a maximum drawdown of "
            f"{portfolio['maximum_drawdown']:.2%}."
        )
        shares = portfolio.get("percentage_risk_contributions")
        if shares:
            text += " Share of its volatility: " + ", ".join(
                f"{ticker} {share:.0%}" for ticker, share in shares.items()
            ) + "."
        out.add(
            text,
            [
                out.add_prices(ticker, start, end)
                for ticker in portfolio["weights"]
            ],
        )

    snapshot = data.get("snapshot")
    if snapshot:
        values = [
            f"{label} {snapshot[field]:,.2f}"
            for field, label in TECHNICAL_FIELDS
            if snapshot.get(field) is not None
        ]
        if values:
            out.add(
                f"{tickers[0]} technical indicators on {end}: "
                f"{', '.join(values)}.",
                [out.add_prices(tickers[0], start, end)],
                ticker=tickers[0],
            )

    observations = data.get("observations")
    if observations:
        field = request.get("price_type", "adj_close")
        first, last = observations[0], observations[-1]
        out.add(
            f"{tickers[0]} closed at ${last[field]:,.2f} on {last['date']}, "
            f"against ${first[field]:,.2f} on {first['date']} "
            f"({field.replace('_', ' ')}).",
            [out.add_prices(tickers[0], first["date"], last["date"])],
            ticker=tickers[0],
        )
    return response.warnings, response.limitations


# Risk


def _risk_evidence_key(out, item):
    """Risk and peer engines share one evidence format."""
    ticker = item["ticker"]
    source_type = as_text(item["source_type"])
    available = to_date(item.get("available_date"))
    if source_type == "financial":
        return out.add_evidence(
            key=f"filing:{item['source_reference']}",
            source_type="sec_filing",
            label=f"{ticker} SEC filing dated {available}",
            ticker=ticker,
            available_date=available,
            url=item.get("source_url"),
        )
    if source_type == "market":
        observed = to_date(item["observation_date"])
        return out.add_evidence(
            key=f"market:{item['evidence_id']}",
            source_type="market_prices",
            label=f"{ticker} daily prices to {observed}",
            ticker=ticker,
            available_date=observed,
        )
    return out.add_evidence(
        key=f"passage:{item['evidence_id']}",
        source_type="sec_passage",
        label=f"{ticker} {item['source_name']}, filed {available}",
        ticker=ticker,
        available_date=available,
        url=item.get("source_url"),
    )


# These compare two amounts. Every other risk indicator is a fraction,
# shown as a percentage so it matches the same measure elsewhere.
MULTIPLES = {"current_ratio", "cash_ratio"}


def format_indicator(name, value):
    return f"{value:,.2f}" if name in MULTIPLES else f"{value:.1%}"


def read_risk(response, out):
    execution = response.execution
    if execution is None:
        return response.resolution.warnings, []

    data = execution.data
    keys = {
        item["evidence_id"]: item for item in data.get("evidence") or []
    }

    for item in data.get("indicators") or []:
        value = item.get("value")
        severity = as_text(item["severity"])
        if value is None or severity == "unassessed":
            continue
        name = item["name"].replace("_", " ")
        shown = format_indicator(item["name"], value)
        out.add(
            f"{item['ticker']} {name}: {shown}, "
            f"rated {severity} risk by this project's thresholds.",
            [
                _risk_evidence_key(out, keys[ref])
                for ref in item["evidence_ids"]
                if ref in keys
            ],
            ticker=item["ticker"],
            row=item["name"],
            cell=f"{shown} ({severity})",
        )

    for item in data.get("findings") or []:
        out.add(
            f"{item['ticker']} disclosure: {item['claim']}",
            [
                _risk_evidence_key(out, keys[ref])
                for ref in item["evidence_ids"]
                if ref in keys
            ],
            ticker=item["ticker"],
        )
    return execution.warnings, execution.limitations


# Competitor


def _peer_financial(out, data):
    evidence = {item["evidence_id"]: item for item in data["evidence"]}
    for item in data["values"]:
        value = to_decimal(item.get("value"))
        if value is None:
            continue
        end = to_date(item.get("period_end"))
        out.add_fiscal_figure(
            item["ticker"],
            item["metric"],
            value,
            item["unit"],
            end,
            [
                _risk_evidence_key(out, evidence[ref])
                for ref in item["evidence_ids"]
            ],
        )


def _peer_market(out, data):
    sources = {item["ticker"]: item for item in data["evidence"]}
    for item in data["companies"]:
        source = sources.get(item["ticker"])
        if source is None:
            continue
        _add_performance(
            out,
            item["ticker"],
            item,
            source["first_observation"],
            source["last_observation"],
        )

    relative = data.get("relative")
    request = data["request"]
    if relative and sources:
        starts = {str(item["first_observation"]) for item in sources.values()}
        ends = {str(item["last_observation"]) for item in sources.values()}
        value = relative["relative_return"]
        out.add(
            f"{request['target']} "
            f"{'beat' if value >= 0 else 'trailed'} an equal-weight peer "
            f"group ({', '.join(request['peers'])}) with a relative return "
            f"of {value:.2%} from {min(starts)} to {max(ends)}.",
            [
                out.add_prices(
                    ticker,
                    source["first_observation"],
                    source["last_observation"],
                )
                for ticker, source in sources.items()
            ],
        )


def _peer_qualitative(out, data):
    evidence = {item["evidence_id"]: item for item in data["evidence"]}
    for item in data["findings"]:
        keys = []
        for ref in item["evidence_ids"]:
            source = evidence.get(ref)
            if source is None:
                continue
            filed = to_date(source["filing_date"])
            keys.append(
                out.add_evidence(
                    key=f"passage:{source['chunk_id']}",
                    source_type="sec_passage",
                    label=(
                        f"{source['ticker']} {source['form']}, "
                        f"{source['section_name']}, filed {filed}"
                    ),
                    ticker=source["ticker"],
                    available_date=filed,
                    url=source["source_url"],
                )
            )
        dimension = as_text(item["dimension"]).replace("_", " ")
        out.add(
            f"{item['ticker']} disclosure on {dimension}: {item['claim']}",
            keys,
            ticker=item["ticker"],
        )


PEER_READERS = {
    "financial": _peer_financial,
    "market": _peer_market,
    "qualitative": _peer_qualitative,
}


def read_competitor(response, out):
    execution = response.execution
    if execution is None:
        return response.resolution.warnings, []
    if execution.data is None:
        return execution.warnings, []

    warnings = list(execution.warnings)
    for result in execution.data.results:
        reader = PEER_READERS.get(result.domain.value)
        if result.status.value in ACCEPTED and reader:
            reader(out, result.data)
        else:
            warnings.extend(result.warnings)
    return warnings, execution.limitations


# SEC filings and news


def read_sec(response, out):
    sources = {item.evidence_id: item for item in response.sources}
    for claim in response.claims:
        keys = []
        tickers = set()
        for ref in claim["evidence_ids"]:
            source = sources.get(ref)
            if source is None:
                continue
            tickers.add(source.ticker)
            keys.append(
                out.add_evidence(
                    key=f"passage:{source.chunk_id}",
                    source_type="sec_passage",
                    label=(
                        f"{source.ticker} {source.form}, "
                        f"{source.section_name}, filed {source.filing_date}"
                    ),
                    ticker=source.ticker,
                    available_date=source.filing_date,
                    url=source.source_url,
                    passage=source.text,
                )
            )
        out.add(
            claim["claim"],
            keys,
            ticker=tickers.pop() if len(tickers) == 1 else None,
        )
    return response.warnings, []


def read_news(response, out):
    for item in response.items:
        key = out.add_evidence(
            key=f"news:{item.article_id}",
            source_type=(
                "sec_filing"
                if item.kind == "sec_filing"
                else "company_announcement"
            ),
            label=f"{item.source_name}, {item.published_date}",
            ticker=item.ticker,
            available_date=item.published_date,
            url=item.source_url,
        )
        statement = (
            f"{item.ticker} filed {item.title} on {item.published_date}."
            if item.kind == "sec_filing"
            else f'{item.ticker} published "{item.title}" '
            f"on {item.published_date}."
        )
        out.add(statement, [key], ticker=item.ticker)
    return response.warnings, response.limitations


# Running specialists


def build_financial():
    from agents.nodes.deterministic_financial import (
        DeterministicFinancialAgent,
    )

    return DeterministicFinancialAgent()


def build_market():
    from agents.nodes.market_analyst import MarketIntelligenceAgent

    return MarketIntelligenceAgent()


@lru_cache(maxsize=1)
def shared_sec_researcher():
    """One filing researcher for the three specialists that read filings.

    Each researcher loads the index, the embedding model, the reranker and
    the claim checker, so separate copies cost memory and time.
    """
    from agents.nodes.sec_research import SECResearchAgent

    return SECResearchAgent()


def build_risk():
    from agents.nodes.adaptive_sec import AdaptiveSECResearchAgent
    from agents.nodes.natural_language_risk import NaturalLanguageRiskAgent
    from agents.nodes.risk_analyst import RiskIntelligenceAgent
    from agents.tools.risk_executor import RiskExecutor
    from risk.qualitative_engine import QualitativeRiskEngine
    from risk.unified_engine import UnifiedRiskEngine

    filings = QualitativeRiskEngine(
        agent=AdaptiveSECResearchAgent(agent=shared_sec_researcher())
    )
    executor = RiskExecutor(
        unified_engine=UnifiedRiskEngine(qualitative_engine=filings)
    )
    return NaturalLanguageRiskAgent(
        agent=RiskIntelligenceAgent(executor=executor)
    )


def build_competitor():
    from agents.nodes.competitor_analyst import CompetitorAnalystAgent
    from agents.nodes.natural_language_competitor import (
        NaturalLanguageCompetitorAgent,
    )
    from competitor.qualitative_engine import QualitativeCompetitorEngine
    from competitor.unified_engine import UnifiedCompetitorEngine
    from competitor.unified_schemas import ResearchDomain

    engine = UnifiedCompetitorEngine(
        factories={
            ResearchDomain.QUALITATIVE: lambda: QualitativeCompetitorEngine(
                agent=shared_sec_researcher()
            )
        }
    )
    return NaturalLanguageCompetitorAgent(
        agent=CompetitorAnalystAgent(engine=engine)
    )


def build_sec():
    from agents.nodes.adaptive_sec import AdaptiveSECResearchAgent

    return AdaptiveSECResearchAgent(agent=shared_sec_researcher())


def build_news():
    from agents.nodes.news_analyst import NewsAnalystAgent

    return NewsAnalystAgent()


def _base(task, request):
    return {
        "question": task.question,
        "tickers": task.tickers,
        "as_of": request.as_of,
        "mode": request.mode,
    }


def ask_financial(agent, task, request):
    return agent.research(AgentResearchRequest(**_base(task, request)))


def ask_market(agent, task, request):
    return agent.research(MarketResearchRequest(**_base(task, request)))


def ask_risk(agent, task, request):
    context = RiskResearchContext(
        as_of=request.as_of, tickers=tuple(task.tickers)
    )
    return agent.research(task.question, context)


def ask_competitor(agent, task, request):
    context = CompetitorSecurityContext(
        as_of=request.as_of, allowed_tickers=tuple(task.tickers)
    )
    return agent.research(task.question, context)


def ask_sec(agent, task, request):
    return agent.research(
        SECResearchRequest(
            **_base(task, request),
            start_date=task.period.start if task.period else None,
        )
    )


def ask_news(agent, task, request):
    return agent.research(
        NewsAgentRequest(
            **_base(task, request),
            start_date=task.period.start,
            end_date=task.period.end,
        )
    )


SPECIALISTS = {
    AgentName.FINANCIAL: (build_financial, ask_financial, read_financial),
    AgentName.MARKET: (build_market, ask_market, read_market),
    AgentName.RISK: (build_risk, ask_risk, read_risk),
    AgentName.COMPETITOR: (
        build_competitor, ask_competitor, read_competitor,
    ),
    AgentName.SEC_RESEARCH: (build_sec, ask_sec, read_sec),
    AgentName.NEWS: (build_news, ask_news, read_news),
}


class SpecialistTeam:
    """Builds each specialist on first use and keeps it for later tasks."""

    def __init__(self, agents=None):
        self.agents = dict(agents or {})

    def get(self, name):
        if name not in self.agents:
            self.agents[name] = SPECIALISTS[name][0]()
        return self.agents[name]

    def run(self, task, request) -> TaskOutcome:
        started = time.perf_counter()

        def outcome(status, **fields):
            return TaskOutcome(
                task=task,
                status=status,
                latency_ms=(time.perf_counter() - started) * 1000,
                **fields,
            )

        _, ask, read = SPECIALISTS[task.agent]
        out = Collector(task.agent)
        try:
            response = ask(self.get(task.agent), task, request)
            agent_status = as_text(response.status)
            warnings, limitations = read(response, out)
        except FileNotFoundError as error:
            return outcome(
                TaskStatus.UNAVAILABLE,
                warnings=[
                    "Local data file is missing: "
                    f"{Path(str(error.filename)).name}"
                ],
            )
        except Exception as error:
            # One specialist failing must not lose the others' results.
            logger.exception("%s failed on %s", task.agent.value, task.task_id)
            return outcome(
                TaskStatus.FAILED,
                warnings=[f"Unexpected {type(error).__name__}"],
            )

        if agent_status in ACCEPTED and out.findings:
            status = TaskStatus.ANSWERED
        else:
            status = STATUS_MAP.get(agent_status, TaskStatus.NO_EVIDENCE)
            # Only an accepted answer may contribute findings.
            out.findings, out.evidence = [], {}

        for finding in out.findings:
            finding.task_id = task.task_id
        return outcome(
            status,
            agent_status=agent_status,
            findings=out.findings,
            evidence=list(out.evidence.values()),
            warnings=list(dict.fromkeys(warnings)),
            limitations=list(dict.fromkeys(limitations)),
        )
