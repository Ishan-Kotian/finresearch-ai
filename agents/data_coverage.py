"""What the local datasets cover, so default periods match real data."""

from datetime import date

import pandas as pd

from financial.fiscal_calendar import FinancialFiscalCalendar
from financial.period_classifier import parse_date
from financial.point_in_time import DEFAULT_PATH
from market.settings import MARKET_VALIDATED_PATH


class LocalDataCoverage:
    def __init__(
        self,
        facts_path=DEFAULT_PATH,
        prices_path=MARKET_VALIDATED_PATH,
    ):
        self.facts_path = facts_path
        self.prices_path = prices_path
        self._facts = None
        self._prices = None

    def fiscal_year_ends(self, tickers, as_of: date) -> dict:
        """Year-end dates filed by the cutoff: {ticker: {year: date}}.

        Companies without a filed year are left out.
        """
        if self._facts is None:
            try:
                facts = pd.read_parquet(
                    self.facts_path,
                    columns=[
                        "ticker", "metric", "form",
                        "start_date", "end_date", "filed_date",
                    ],
                )
            except FileNotFoundError:
                return {}
            facts["ticker"] = facts["ticker"].str.strip().str.upper()
            facts["filed_date"] = facts["filed_date"].map(parse_date)
            self._facts = facts

        facts = self._facts
        filed = facts["filed_date"].map(
            lambda value: not pd.isna(value) and value <= as_of
        )
        available = facts[filed & facts["ticker"].isin(tickers)]
        if available.empty:
            return {}
        try:
            calendar = FinancialFiscalCalendar(available)
        except ValueError:
            return {}
        return {
            ticker: {item.fiscal_year: item.end_date for item in years}
            for ticker, years in calendar.boundaries.items()
        }

    def load_prices(self):
        if self._prices is None:
            try:
                prices = pd.read_parquet(
                    self.prices_path, columns=["ticker", "date", "adj_close"]
                )
            except FileNotFoundError:
                return None
            prices["date"] = pd.to_datetime(prices["date"])
            self._prices = prices
        return self._prices

    def price_history(self, tickers, start: date, end: date):
        """Adjusted closes on dates every company has, or None."""
        prices = self.load_prices()
        if prices is None:
            return None
        prices = prices[
            prices["ticker"].isin(tickers)
            & prices["date"].between(pd.Timestamp(start), pd.Timestamp(end))
        ]
        table = prices.pivot(index="date", columns="ticker", values="adj_close")
        if set(table.columns) != set(tickers):
            return None
        return table[list(tickers)].dropna()

    def latest_price_date(self, tickers, as_of: date) -> date | None:
        """Latest date with a price for every company by the cutoff."""
        prices = self.load_prices()
        if prices is None:
            return None
        prices = prices[
            prices["ticker"].isin(tickers)
            & (prices["date"] <= pd.Timestamp(as_of))
        ]
        latest = prices.groupby("ticker")["date"].max()
        if set(latest.index) != set(tickers):
            return None
        return latest.min().date()
