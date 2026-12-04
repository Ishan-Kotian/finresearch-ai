from financial.point_in_time import (
    PointInTimeFinancialStore,
)

from financial.point_in_time_schemas import (
    FinancialFactRequest,
    FactStatus,
    SelectionPolicy,
)

from financial.statement_engine import (
    FinancialStatementEngine,
)

from financial.statement_schemas import (
    FinancialStatementRequest,
)

from financial.comparison_engine import (
    FinancialComparisonEngine,
)

from financial.annual_growth import (
    calculate_annual_growth,
)

from financial.growth_engine import (
    calculate_growth,
    calculate_ttm,
)

from financial.tools.integrity import (
    FinancialIntegrityService,
)

from financial.tools.schemas import (
    FinancialToolResult,
    ToolStatus,
)


class FinancialToolHandlers:

    def __init__(self, store=None):

        self.store = (
            store
            if store is not None
            else PointInTimeFinancialStore.from_parquet()
        )

        self.integrity = FinancialIntegrityService(
            self.store
        )

        self.statement = FinancialStatementEngine(
            store=self.store
        )

        self.comparison = None

    @staticmethod
    def result(
        name,
        status,
        data=None,
        warnings=None,
    ):

        return FinancialToolResult(

            tool_name=name,

            status=status,

            data=data or {},

            warnings=warnings or [],
        )

    def get_financial_metric(self, request):

        name = "get_financial_metric"

        response = self.store.retrieve(

            FinancialFactRequest(

                **request.model_dump()
            )
        )

        status = (

            ToolStatus.SUCCESS

            if response.status == FactStatus.FOUND

            else ToolStatus.UNAVAILABLE
        )

        return self.result(

            name,

            status,

            response.model_dump(mode="json"),

            response.warnings,
        )

    def get_financial_statement(self, request):

        name = "get_financial_statement"

        boundary = self.integrity.annual_boundary(

            request.ticker,

            request.fiscal_year,

            request.as_of,
        )

        if boundary is None:

            return self.result(

                name,

                ToolStatus.UNAVAILABLE,

                warnings=[
                    "Fiscal-year boundary unavailable"
                ],
            )

        response = self.statement.reconstruct(

            FinancialStatementRequest(

                ticker=request.ticker,

                start_date=boundary.start_date,

                end_date=boundary.end_date,

                as_of=request.as_of,

                policy=request.policy,
            )
        )

        items = (

            response.income_statement

            + response.balance_sheet

            + response.cash_flow_statement
        )

        available = sum(

            item.value is not None

            for item in items
        )

        if available == 0:

            status = ToolStatus.UNAVAILABLE

        elif available == len(items):

            status = ToolStatus.SUCCESS

        else:

            status = ToolStatus.PARTIAL

        return self.result(

            name,

            status,

            response.model_dump(mode="json"),
        )

    def reconcile_financials(self, request):

        name = "reconcile_financials"

        response = self.integrity.reconcile(
            request
        )

        if response is None:

            return self.result(
                name,
                ToolStatus.UNAVAILABLE,
            )

        status = (

            ToolStatus.SUCCESS

            if self.integrity.is_reconciled(response)

            else ToolStatus.PARTIAL
        )

        return self.result(

            name,

            status,

            response.model_dump(mode="json"),

            response.warnings,
        )

    def get_quarterly_financials(self, request):

        name = "get_quarterly_financials"

        reconciliation = self.integrity.reconcile(
            request
        )

        if not self.integrity.is_reconciled(
            reconciliation
        ):

            return self.result(

                name,

                ToolStatus.BLOCKED,

                data={

                    "reconciliation_status": (

                        reconciliation.status.value

                        if reconciliation

                        else "unavailable"
                    )
                },

                warnings=[
                    "Quarterly financial integrity "
                    "could not be established"
                ],
            )

        quarters = self.integrity.reconstruct_quarters(
            request
        )

        return self.result(

            name,

            ToolStatus.SUCCESS,

            data={

                "ticker": request.ticker,

                "metric": request.metric,

                "fiscal_year": request.fiscal_year,

                "quarters": [

                    quarter.model_dump(mode="json")

                    for quarter in quarters
                ],

                "reconciliation": (
                    reconciliation.model_dump(
                        mode="json"
                    )
                ),
            },

            warnings=reconciliation.warnings,
        )

    def calculate_annual_growth(self, request):

        name = "calculate_annual_growth"

        previous_request = request.model_copy(

            update={
                "fiscal_year": request.fiscal_year - 1
            }
        )

        current = self.integrity.annual_fact(
            request
        )

        previous = self.integrity.annual_fact(
            previous_request
        )

        if current is None or previous is None:

            return self.result(

                name,

                ToolStatus.UNAVAILABLE,

                warnings=[
                    "Consecutive fiscal years unavailable"
                ],
            )

        response = calculate_annual_growth(

            current,

            previous,
        )

        status = (

            ToolStatus.SUCCESS

            if response.growth_percent is not None

            else ToolStatus.PARTIAL

            if response.absolute_change is not None

            else ToolStatus.UNAVAILABLE
        )

        return self.result(

            name,

            status,

            response.model_dump(mode="json"),

            response.warnings,
        )

    def verified_quarter(self, request):

        reconciliation = self.integrity.reconcile(
            request
        )

        if not self.integrity.is_reconciled(
            reconciliation
        ):

            return None

        quarters = self.integrity.reconstruct_quarters(
            request
        )

        matches = [

            quarter

            for quarter in quarters

            if quarter.request.quarter
            == request.quarter
        ]

        return (

            matches[0]

            if len(matches) == 1

            else None
        )

    def calculate_quarterly_growth(self, request):

        name = "calculate_quarterly_growth"

        if request.comparison == "yoy":

            previous_year = request.fiscal_year - 1

            previous_quarter = request.quarter

        elif request.quarter == 1:

            previous_year = request.fiscal_year - 1

            previous_quarter = 4

        else:

            previous_year = request.fiscal_year

            previous_quarter = request.quarter - 1

        previous_request = request.model_copy(

            update={

                "fiscal_year": previous_year,

                "quarter": previous_quarter,
            }
        )

        current = self.verified_quarter(request)

        previous = self.verified_quarter(
            previous_request
        )

        if current is None or previous is None:

            return self.result(

                name,

                ToolStatus.BLOCKED,

                warnings=[
                    "One or more quarters failed "
                    "financial integrity checks"
                ],
            )

        response = calculate_growth(

            current,

            previous,

            request.comparison,
        )

        data = response.model_dump(mode="json")

        data["current_period"] = current.model_dump(
            mode="json"
        )

        data["previous_period"] = previous.model_dump(
            mode="json"
        )

        return self.result(

            name,

            ToolStatus.SUCCESS

            if response.growth_percent is not None

            else ToolStatus.PARTIAL,

            data,

            response.warnings,
        )

    def calculate_ttm(self, request):

        name = "calculate_ttm"

        quarters = []

        year = request.fiscal_year

        quarter = request.quarter

        for _ in range(4):

            period_request = request.model_copy(

                update={

                    "fiscal_year": year,

                    "quarter": quarter,
                }
            )

            response = self.verified_quarter(
                period_request
            )

            if response is None:

                return self.result(

                    name,

                    ToolStatus.BLOCKED,

                    warnings=[
                        "Four reconciled consecutive "
                        "quarters are required"
                    ],
                )

            quarters.append(response)

            quarter -= 1

            if quarter == 0:

                quarter = 4

                year -= 1

        value = calculate_ttm(quarters)

        ordered = sorted(

            quarters,

            key=lambda item: item.request.quarter_end,
        )

        return self.result(

            name,

            ToolStatus.SUCCESS

            if value is not None

            else ToolStatus.UNAVAILABLE,

            data={

                "ticker": request.ticker,

                "metric": request.metric,

                "value": (
                    str(value)
                    if value is not None
                    else None
                ),

                "unit": ordered[0].unit,

                "formula": "Sum of four consecutive quarters",

                "start_date": (
                    ordered[0].request.quarter_start
                    .isoformat()
                ),

                "end_date": (
                    ordered[-1].request.quarter_end
                    .isoformat()
                ),

                "quarters": [

                    item.model_dump(mode="json")

                    for item in ordered
                ],
            },
        )

    def compare_companies(self, request):

        name = "compare_companies"

        if (
            request.policy
            != SelectionPolicy.LATEST_AVAILABLE
        ):

            return self.result(

                name,

                ToolStatus.BLOCKED,

                warnings=[
                    "Comparison engine currently supports "
                    "latest-available disclosure policy only"
                ],
            )

        if self.comparison is None:

            self.comparison = FinancialComparisonEngine(

                statement_engine=self.statement
            )

        response = self.comparison.compare(

            tickers=request.tickers,

            metric=request.metric,

            fiscal_year=request.fiscal_year,

            as_of=request.as_of,
        )

        if response.available_companies < 2:

            status = ToolStatus.UNAVAILABLE

        elif response.missing_companies:

            status = ToolStatus.PARTIAL

        else:

            status = ToolStatus.SUCCESS

        return self.result(

            name,

            status,

            response.model_dump(mode="json"),

            response.warnings,
        )
