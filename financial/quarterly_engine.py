import time

from datetime import timedelta

from financial.metric_registry import get_metric

from financial.metric_schemas import MetricPeriodType

from financial.point_in_time import (
    PointInTimeFinancialStore,
)

from financial.point_in_time_schemas import (
    FinancialFactRequest,
    FactStatus,
)

from financial.period_classifier import duration_days

from financial.quarterly_schemas import (
    QuarterlyFinancialResponse,
    QuarterlyStatus,
)


ADDITIVE_METRICS = frozenset({

    "revenue",

    "gross_profit",

    "operating_income",

    "net_income",

    "rd_expense",

    "operating_cash_flow",

    "capital_expenditure",
})


CUMULATIVE_DURATION_RANGES = {

    1: (80, 105),

    2: (165, 200),

    3: (250, 295),

    4: (350, 385),
}


class QuarterlyFinancialEngine:

    def __init__(self, store=None):

        self.store = (
            store
            if store is not None
            else PointInTimeFinancialStore.from_parquet()
        )

    def retrieve_fact(
        self,
        request,
        start_date,
        end_date,
    ):

        return self.store.retrieve(

            FinancialFactRequest(

                ticker=request.ticker,

                metric=request.metric,

                start_date=start_date,

                end_date=end_date,

                as_of=request.as_of,

                policy=request.policy,
            )
        )

    @staticmethod
    def validate_quarter(request):

        days = duration_days(

            request.quarter_start,

            request.quarter_end,
        )

        if not 80 <= days <= 105:

            raise ValueError(
                "Invalid standalone quarter duration"
            )

        elapsed = duration_days(

            request.fiscal_year_start,

            request.quarter_end,
        )

        minimum, maximum = (
            CUMULATIVE_DURATION_RANGES[
                request.quarter
            ]
        )

        if not minimum <= elapsed <= maximum:

            raise ValueError(
                "Quarter does not align with fiscal year"
            )

        if request.quarter > 1:

            previous_end = (
                request.quarter_start
                - timedelta(days=1)
            )

            previous_days = duration_days(

                request.fiscal_year_start,

                previous_end,
            )

            minimum, maximum = (
                CUMULATIVE_DURATION_RANGES[
                    request.quarter - 1
                ]
            )

            if not minimum <= previous_days <= maximum:

                raise ValueError(
                    "Previous cumulative period mismatch"
                )

    def reconstruct(self, request):

        started = time.perf_counter()

        definition = get_metric(request.metric)

        request = request.model_copy(
            update={
                "ticker": request.ticker.strip().upper(),
                "metric": definition.metric,
            }
        )

        result = QuarterlyFinancialResponse(

            request=request,

            status=QuarterlyStatus.UNAVAILABLE,

            unit=definition.unit,
        )

        def finish():

            result.latency_ms = (
                time.perf_counter() - started
            ) * 1000

            return result

        self.validate_quarter(request)

        if (
            definition.period_type
            == MetricPeriodType.INSTANT
        ):

            result.status = QuarterlyStatus.UNSUPPORTED

            result.warnings.append(
                "Use point-in-time retrieval "
                "for balance-sheet metrics"
            )

            return finish()

        # Prefer directly reported quarterly facts.

        direct = self.retrieve_fact(

            request,

            request.quarter_start,

            request.quarter_end,
        )

        if direct.status == FactStatus.CONFLICTING:

            result.status = QuarterlyStatus.CONFLICTING

            result.warnings.extend(direct.warnings)

            return finish()

        if direct.status == FactStatus.FOUND:

            result.status = QuarterlyStatus.REPORTED

            result.value = direct.selected.value

            result.sources = [direct.selected]

            result.formula = "Directly reported value"

            result.warnings.extend(direct.warnings)

            return finish()

        # Q1 is already a standalone period.

        if request.quarter == 1:

            result.warnings.append(
                "No eligible first-quarter disclosure"
            )

            return finish()

        if request.metric not in ADDITIVE_METRICS:

            result.status = QuarterlyStatus.UNSUPPORTED

            result.warnings.append(
                "Metric cannot be reconstructed "
                "using cumulative subtraction"
            )

            return finish()

        previous_end = (

            request.quarter_start

            - timedelta(days=1)
        )

        current = self.retrieve_fact(

            request,

            request.fiscal_year_start,

            request.quarter_end,
        )

        previous = self.retrieve_fact(

            request,

            request.fiscal_year_start,

            previous_end,
        )

        if any(

            response.status == FactStatus.CONFLICTING

            for response in [current, previous]
        ):

            result.status = QuarterlyStatus.CONFLICTING

            result.warnings.append(
                "Conflicting cumulative disclosures"
            )

            return finish()

        if any(

            response.status != FactStatus.FOUND

            for response in [current, previous]
        ):

            result.warnings.append(
                "Missing cumulative financial inputs"
            )

            return finish()

        current_fact = current.selected

        previous_fact = previous.selected

        result.sources = [
            current_fact,
            previous_fact,
        ]

        if (
            current_fact.unit != previous_fact.unit
            or current_fact.xbrl_concept
            != previous_fact.xbrl_concept
        ):

            result.warnings.append(
                "Cumulative facts use incompatible "
                "units or XBRL concepts"
            )

            return finish()

        if (
            current_fact.start_date
            != previous_fact.start_date
        ):

            result.warnings.append(
                "Cumulative periods have different starts"
            )

            return finish()

        if current.value_changed or previous.value_changed:

            result.warnings.append(
                "Cumulative inputs have changed disclosure "
                "values; accounting consistency unresolved"
            )

            return finish()

        result.inputs = {

            "current_cumulative": current_fact.value,

            "previous_cumulative": previous_fact.value,
        }

        result.value = (

            current_fact.value

            - previous_fact.value
        )

        result.formula = (
            "current_cumulative - previous_cumulative"
        )

        result.status = QuarterlyStatus.DERIVED

        if current_fact.accession != previous_fact.accession:

            result.warnings.append(
                "Derived from separate filings; "
                "accounting basis consistency not guaranteed"
            )

        return finish()
