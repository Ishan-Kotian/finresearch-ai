"""Made-up data for running the real specialists without a data download.

The numbers and links are invented. They only need the right shape.
"""

import json
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from financial.fiscal_calendar import FinancialFiscalCalendar
from financial.metric_registry import get_metric
from financial.point_in_time import PointInTimeFinancialStore
from market.history_store import HistoricalMarketStore


AS_OF = date(2026, 3, 31)

ANNUAL = {
    "revenue": 1000,
    "gross_profit": 600,
    "operating_income": 300,
    "net_income": 200,
    "eps_diluted": 2,
    "rd_expense": 150,
    "operating_cash_flow": 280,
    "capital_expenditure": 80,
    "total_assets": 2000,
    "total_liabilities": 900,
    "shareholders_equity": 1100,
    "cash_equivalents": 400,
    "current_assets": 900,
    "current_liabilities": 450,
}
SCALE = {"NVDA": 3, "AMD": 1}
GROWTH = {2023: 0.6, 2024: 0.8, 2025: 1.0}


def build_facts():
    rows = []
    for ticker, scale in SCALE.items():
        for year, growth in GROWTH.items():
            for metric, value in ANNUAL.items():
                try:
                    definition = get_metric(metric)
                except ValueError:
                    continue
                per_share = definition.unit == "USD/shares"
                rows.append(
                    {
                        "ticker": ticker,
                        "metric": metric,
                        "xbrl_concept": definition.concepts[0],
                        "value": value
                        * growth
                        * (1 if per_share else scale * 1_000_000),
                        "unit": definition.unit,
                        "start_date": (
                            None
                            if definition.period_type.value == "instant"
                            else f"{year}-01-01"
                        ),
                        "end_date": f"{year}-12-31",
                        "filed_date": f"{year + 1}-02-15",
                        "accession": f"synthetic-{ticker}-{year}",
                        "form": "10-K",
                        "source_url": (
                            "https://www.sec.gov/Archives/synthetic/"
                            f"{ticker}-{year}.htm"
                        ),
                    }
                )
    rows.extend(build_quarterly_revenue())
    return pd.DataFrame(rows)


def build_quarterly_revenue():
    """Q1 to Q3 from 10-Qs. The quarterly engine works out Q4 itself."""
    definition = get_metric("revenue")
    quarters = [
        ("01-01", "03-31", "05-01", 0.2),
        ("04-01", "06-30", "08-01", 0.24),
        ("07-01", "09-30", "11-01", 0.26),
    ]
    rows = []
    for ticker, scale in SCALE.items():
        for year, growth in GROWTH.items():
            year_to_date = 0
            for number, (start, end, filed, share) in enumerate(quarters, 1):
                value = ANNUAL["revenue"] * growth * scale * 1_000_000
                year_to_date += share
                periods = {start: share, "01-01": year_to_date}
                for period_start, part in periods.items():
                    accession = f"synthetic-{ticker}-{year}-Q{number}"
                    rows.append(
                        {
                            "ticker": ticker,
                            "metric": "revenue",
                            "xbrl_concept": definition.concepts[0],
                            "value": round(value * part),
                            "unit": definition.unit,
                            "start_date": f"{year}-{period_start}",
                            "end_date": f"{year}-{end}",
                            "filed_date": f"{year}-{filed}",
                            "accession": accession,
                            "form": "10-Q",
                            "source_url": (
                                "https://www.sec.gov/Archives/synthetic/"
                                f"{accession}.htm"
                            ),
                        }
                    )
    return rows


def write_calendar(facts, path):
    """The comparison tool reads fiscal years from a prepared file."""
    calendar = FinancialFiscalCalendar(facts.facts).export()
    path.write_text(json.dumps(calendar))
    return path


def build_prices(end="2026-03-20"):
    sessions = mcal.get_calendar("NYSE").schedule("2024-01-01", end).index
    frames = []
    for seed, ticker in enumerate(SCALE):
        random = np.random.default_rng(seed)
        close = 100 * np.exp(
            np.cumsum(random.normal(0.0005, 0.02, len(sessions)))
        )
        frames.append(
            pd.DataFrame(
                {
                    "ticker": ticker,
                    "date": sessions,
                    "open": close,
                    "high": close * 1.01,
                    "low": close * 0.99,
                    "close": close,
                    "adj_close": close,
                    "volume": 1_000_000,
                    "ingested_at": datetime(2026, 3, 21, tzinfo=timezone.utc),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


class SyntheticCoverage:
    """Matches the synthetic facts and prices above."""

    def fiscal_year_ends(self, tickers, as_of):
        years = {
            year: date(year, 12, 31)
            for year in GROWTH
            if date(year + 1, 2, 15) <= as_of
        }
        return {ticker: dict(years) for ticker in tickers} if years else {}

    def price_history(self, tickers, start, end):
        prices = build_prices()
        prices = prices[
            prices["date"].between(pd.Timestamp(start), pd.Timestamp(end))
        ]
        table = prices.pivot(index="date", columns="ticker", values="close")
        return table[list(tickers)]

    def latest_price_date(self, tickers, as_of):
        return min(as_of, date(2026, 3, 20))


def build_team(directory, news_loaders=None):
    """The real specialists on synthetic data. SEC research is left out."""
    from agents.nodes.competitor_analyst import CompetitorAnalystAgent
    from agents.nodes.deterministic_financial import (
        DeterministicFinancialAgent,
    )
    from agents.nodes.market_analyst import MarketIntelligenceAgent
    from agents.nodes.natural_language_competitor import (
        NaturalLanguageCompetitorAgent,
    )
    from agents.nodes.natural_language_risk import NaturalLanguageRiskAgent
    from agents.nodes.news_analyst import NewsAnalystAgent
    from agents.nodes.risk_analyst import RiskIntelligenceAgent
    from agents.schemas import AgentName
    from agents.supervisor_adapters import SpecialistTeam
    from agents.tools.risk_executor import RiskExecutor
    from competitor.financial_engine import FinancialPeerEngine
    from competitor.market_engine import MarketPeerEngine
    from competitor.unified_engine import UnifiedCompetitorEngine
    from competitor.unified_schemas import ResearchDomain
    from financial.comparison_engine import FinancialComparisonEngine
    from financial.tools.handlers import FinancialToolHandlers
    from financial.tools.registry import FinancialToolRegistry
    from market.tools.factory import build_market_tool_registry
    from risk.financial_engine import FinancialRiskEngine
    from risk.market_engine import MarketRiskEngine
    from risk.unified_engine import UnifiedRiskEngine

    facts = PointInTimeFinancialStore(build_facts())
    prices = HistoricalMarketStore(build_prices())
    risk = UnifiedRiskEngine(
        financial_engine=FinancialRiskEngine(store=facts),
        market_engine=MarketRiskEngine(store=prices),
    )
    peers = UnifiedCompetitorEngine(
        factories={
            ResearchDomain.FINANCIAL: lambda: FinancialPeerEngine(
                store=facts
            ),
            ResearchDomain.MARKET: lambda: MarketPeerEngine(store=prices),
        }
    )
    handlers = FinancialToolHandlers(store=facts)
    handlers.comparison = FinancialComparisonEngine(
        calendar_path=write_calendar(facts, directory / "calendar.json"),
        statement_engine=handlers.statement,
    )
    return SpecialistTeam(
        {
            AgentName.FINANCIAL: DeterministicFinancialAgent(
                registry=FinancialToolRegistry(handlers=handlers)
            ),
            AgentName.MARKET: MarketIntelligenceAgent(
                registry=build_market_tool_registry(store=prices)
            ),
            AgentName.RISK: NaturalLanguageRiskAgent(
                agent=RiskIntelligenceAgent(
                    executor=RiskExecutor(unified_engine=risk)
                )
            ),
            AgentName.COMPETITOR: NaturalLanguageCompetitorAgent(
                agent=CompetitorAnalystAgent(engine=peers)
            ),
            AgentName.NEWS: NewsAnalystAgent(loaders=news_loaders),
        }
    )
