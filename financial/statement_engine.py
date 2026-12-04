import time

from datetime import timedelta

from financial.metric_registry import list_metrics

from financial.metric_schemas import (
    FinancialStatement,
    MetricPeriodType,
)

from financial.point_in_time import (
    PointInTimeFinancialStore,
)

from financial.point_in_time_schemas import (
    FinancialFactRequest,
    FactStatus,
)

from financial.period_classifier import classify_period

from financial.period_schemas import PeriodKind

from financial.statement_schemas import (
    FinancialStatementItem,
    FinancialStatementResponse,
    DerivedFinancialMetric,
)

from financial.calculations import (
    gross_margin,
    operating_margin,
    net_profit_margin,
    free_cash_flow,
    research_intensity,
    return_on_assets,
    return_on_equity,
)


class FinancialStatementEngine:

    def __init__(self, store=None):

        self.store = (
            store
            if store is not None
            else PointInTimeFinancialStore.from_parquet()
        )

    def retrieve_item(
        self,
        definition,
        request,
        instant_date=None,
    ):

        is_instant = (
            definition.period_type
            == MetricPeriodType.INSTANT
        )

        end_date = (
            instant_date
            if instant_date is not None
            else request.end_date
        )

        response = self.store.retrieve(

            FinancialFactRequest(

                ticker=request.ticker,

                metric=definition.metric,

                start_date=(
                    None
                    if is_instant
                    else request.start_date
                ),

                end_date=end_date,

                as_of=request.as_of,

                policy=request.policy,
            )
        )

        return FinancialStatementItem(

            metric=definition.metric,

            display_name=definition.display_name,

            value=(
                response.selected.value
                if response.selected
                else None
            ),

            unit=definition.unit,

            status=response.status,

            source=response.selected,

            warnings=response.warnings,
        )

    @staticmethod
    def calculate(
        metric,
        unit,
        formula,
        function,
        required,
        items,
        positive_inputs=(),
    ):

        result = DerivedFinancialMetric(

            metric=metric,

            unit=unit,

            formula=formula,
        )

        missing = [

            name

            for name in required

            if (
                name not in items
                or items[name].status != FactStatus.FOUND
                or items[name].value is None
                or items[name].source is None
            )
        ]

        if missing:

            result.warnings.append(
                f"Missing or conflicting inputs: {missing}"
            )

            return result

        result.inputs = {

            name: items[name].value

            for name in required
        }

        result.sources = [

            items[name].source

            for name in required
        ]

        if any(
            items[name].unit != "USD"
            for name in required
        ):

            result.warnings.append(
                "Incompatible financial units"
            )

            return result

        for name in positive_inputs:

            if result.inputs[name] <= 0:

                result.warnings.append(
                    f"{name} must be positive"
                )

                return result

        try:

            result.value = function(
                *[
                    result.inputs[name]
                    for name in required
                ]
            )

        except (ValueError, ArithmeticError) as error:

            result.warnings.append(str(error))

            return result

        if result.value is None:

            result.warnings.append(
                "Calculation undefined for supplied inputs"
            )

        return result

    def reconstruct(self, request):

        started = time.perf_counter()

        statements = {

            statement: []

            for statement in FinancialStatement
        }

        items = {}

        for definition in list_metrics():

            item = self.retrieve_item(
                definition,
                request,
            )

            statements[definition.statement].append(
                item
            )

            items[item.metric] = item

        kind = classify_period(
            request.start_date,
            request.end_date,
        )

        derived = []

        specifications = [

            (
                "gross_margin",
                "%",
                "gross_profit / revenue * 100",
                gross_margin,
                ["gross_profit", "revenue"],
                ["revenue"],
            ),

            (
                "operating_margin",
                "%",
                "operating_income / revenue * 100",
                operating_margin,
                ["operating_income", "revenue"],
                ["revenue"],
            ),

            (
                "net_profit_margin",
                "%",
                "net_income / revenue * 100",
                net_profit_margin,
                ["net_income", "revenue"],
                ["revenue"],
            ),

            (
                "free_cash_flow",
                "USD",
                "operating_cash_flow - capital_expenditure",
                free_cash_flow,
                [
                    "operating_cash_flow",
                    "capital_expenditure",
                ],
                [],
            ),

            (
                "rd_intensity",
                "%",
                "rd_expense / revenue * 100",
                research_intensity,
                ["rd_expense", "revenue"],
                ["revenue"],
            ),
        ]

        for specification in specifications:

            (
                metric,
                unit,
                formula,
                function,
                required,
                positive_inputs,
            ) = specification

            derived.append(

                self.calculate(
                    metric,
                    unit,
                    formula,
                    function,
                    required,
                    items,
                    positive_inputs,
                )
            )

        warnings = []

        # ROA and ROE are calculated only for
        # annual-length reporting periods.

        if kind == PeriodKind.ANNUAL:

            opening_date = (
                request.start_date
                - timedelta(days=1)
            )

            from financial.metric_registry import get_metric

            for metric in [
                "total_assets",
                "shareholders_equity",
            ]:

                items[f"opening_{metric}"] = (
                    self.retrieve_item(
                        get_metric(metric),
                        request,
                        instant_date=opening_date,
                    )
                )

            derived.append(

                self.calculate(

                    "return_on_assets",

                    "%",

                    "net_income / average_assets * 100",

                    return_on_assets,

                    [
                        "net_income",
                        "opening_total_assets",
                        "total_assets",
                    ],

                    items,
                )
            )

            derived.append(

                self.calculate(

                    "return_on_equity",

                    "%",

                    "net_income / average_equity * 100",

                    return_on_equity,

                    [
                        "net_income",
                        "opening_shareholders_equity",
                        "shareholders_equity",
                    ],

                    items,
                )
            )

        else:

            warnings.append(
                "Annual ROA and ROE omitted for "
                "nonannual reporting periods"
            )

        base_items = [

            item

            for statement in statements.values()

            for item in statement
        ]

        available = [

            item

            for item in base_items

            if item.status == FactStatus.FOUND
        ]

        missing = [

            item.metric

            for item in base_items

            if item.status == FactStatus.NOT_FOUND
        ]

        conflicting = [

            item.metric

            for item in base_items

            if item.status == FactStatus.CONFLICTING
        ]

        if missing or conflicting:

            warnings.append(
                "Financial statement has incomplete coverage"
            )

        warnings.append(
            "Financial statements contain the available "
            "registered metrics, not every reported line item"
        )

        return FinancialStatementResponse(

            request=request,

            period_kind=kind.value,

            income_statement=statements[
                FinancialStatement.INCOME_STATEMENT
            ],

            balance_sheet=statements[
                FinancialStatement.BALANCE_SHEET
            ],

            cash_flow_statement=statements[
                FinancialStatement.CASH_FLOW
            ],

            derived_metrics=derived,

            total_metrics=len(base_items),

            available_metrics=len(available),

            missing_metrics=missing,

            conflicting_metrics=conflicting,

            coverage_rate=(
                len(available) / len(base_items)
                if base_items
                else 0
            ),

            warnings=warnings,

            latency_ms=(
                time.perf_counter() - started
            ) * 1000,
        )
