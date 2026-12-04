import json

from pathlib import Path
from datetime import date

from financial.statement_engine import (
    FinancialStatementEngine,
)

from financial.statement_schemas import (
    FinancialStatementRequest,
)

from financial.comparison_schemas import (
    CompanyMetricComparison,
    FinancialComparisonResponse,
)

from financial.metric_registry import get_metric

from financial.point_in_time_schemas import FactStatus


DERIVED_UNITS = {

    "gross_margin": "%",

    "operating_margin": "%",

    "net_profit_margin": "%",

    "free_cash_flow": "USD",

    "rd_intensity": "%",

    "return_on_assets": "%",

    "return_on_equity": "%",
}


class FinancialComparisonEngine:

    def __init__(
        self,
        statement_engine=None,
        calendar_path="data/financial/fiscal_calendar.json",
    ):

        self.engine = (
            statement_engine
            if statement_engine is not None
            else FinancialStatementEngine()
        )

        self.calendar = json.loads(
            Path(calendar_path).read_text()
        )

    def compare(
        self,
        tickers,
        metric,
        fiscal_year,
        as_of,
    ):

        as_of = date.fromisoformat(str(as_of))

        metric = metric.strip().lower()

        if metric in DERIVED_UNITS:

            unit = DERIVED_UNITS[metric]

        else:

            definition = get_metric(metric)

            metric = definition.metric

            unit = definition.unit

        tickers = list(dict.fromkeys(
            ticker.strip().upper()
            for ticker in tickers
        ))

        if len(tickers) < 2:

            raise ValueError(
                "At least two distinct companies required"
            )

        rows = []

        for ticker in tickers:

            row = CompanyMetricComparison(
                ticker=ticker,
                fiscal_year=fiscal_year,
                unit=unit,
            )

            candidates = [
                period
                for period in self.calendar.get(ticker, [])
                if period["fiscal_year"] == fiscal_year
            ]

            if len(candidates) != 1:

                row.warnings.append(
                    "Fiscal-year boundary unavailable or ambiguous"
                )

                rows.append(row)

                continue

            period = candidates[0]

            start = date.fromisoformat(
                period["start_date"]
            )

            end = date.fromisoformat(
                period["end_date"]
            )

            if end > as_of:

                row.warnings.append(
                    "Fiscal year not completed at cutoff"
                )

                rows.append(row)

                continue

            # Verify the annual boundary was supported
            # by an eligible revenue disclosure.

            from financial.point_in_time_schemas import (
                FinancialFactRequest,
            )

            anchor = self.engine.store.retrieve(
                FinancialFactRequest(
                    ticker=ticker,
                    metric="revenue",
                    start_date=start,
                    end_date=end,
                    as_of=as_of,
                )
            )

            if anchor.status != FactStatus.FOUND:

                row.warnings.append(
                    "Annual boundary not confirmed at cutoff"
                )

                rows.append(row)

                continue

            row.start_date = start

            row.end_date = end

            statement = self.engine.reconstruct(
                FinancialStatementRequest(
                    ticker=ticker,
                    start_date=start,
                    end_date=end,
                    as_of=as_of,
                )
            )

            if metric in DERIVED_UNITS:

                for item in statement.derived_metrics:

                    if item.metric == metric:

                        row.value = item.value

                        row.sources = item.sources

                        row.warnings.extend(
                            item.warnings
                        )

                        break

            else:

                items = (
                    statement.income_statement
                    + statement.balance_sheet
                    + statement.cash_flow_statement
                )

                for item in items:

                    if item.metric == metric:

                        row.value = item.value

                        if item.source:

                            row.sources = [item.source]

                        row.warnings.extend(
                            item.warnings
                        )

                        break

            rows.append(row)

        available = [
            row
            for row in rows
            if row.value is not None
        ]

        missing = [
            row.ticker
            for row in rows
            if row.value is None
        ]

        periods = {
            (row.start_date, row.end_date)
            for row in available
        }

        ends = [
            row.end_date
            for row in available
            if row.end_date is not None
        ]

        identical = (
            len(available) >= 2
            and len(periods) == 1
        )

        warnings = []

        if len(periods) > 1:

            warnings.append(
                "Companies have different fiscal reporting "
                "windows. Values are not calendar-aligned."
            )

        if missing:

            warnings.append(
                "One or more companies have unavailable metrics"
            )

        if len(available) < 2:

            warnings.append(
                "Insufficient available companies for comparison"
            )

        return FinancialComparisonResponse(

            metric=metric,

            fiscal_year=fiscal_year,

            as_of=as_of,

            companies=rows,

            available_companies=len(available),

            missing_companies=missing,

            identical_reporting_periods=identical,

            reporting_end_date_spread_days=(
                (max(ends) - min(ends)).days
                if len(ends) >= 2 else None
            ),

            warnings=warnings,
        )
