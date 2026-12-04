from financial.fiscal_calendar import (
    FinancialFiscalCalendar,
)

from financial.period_classifier import parse_date

from financial.quarter_discovery import (
    discover_quarters,
)

from financial.quarterly_engine import (
    QuarterlyFinancialEngine,
    ADDITIVE_METRICS,
)

from financial.quarterly_schemas import (
    QuarterlyFinancialRequest,
)

from financial.point_in_time_schemas import (
    FinancialFactRequest,
)

from financial.reconciliation_engine import (
    FinancialReconciliationEngine,
)

from financial.reconciliation_schemas import (
    ReconciliationStatus,
)


class FinancialIntegrityService:

    def __init__(self, store):

        self.store = store

        self.quarterly = QuarterlyFinancialEngine(
            store=store
        )

        self.reconciliation = (
            FinancialReconciliationEngine()
        )

    def eligible_facts(self, as_of):

        facts = self.store.facts

        cutoff = parse_date(as_of)

        return facts[

            facts["filed_date"].map(parse_date)
            .map(
                lambda value:
                value is not None and value <= cutoff
            )

            &

            facts["end_date"].map(parse_date)
            .map(
                lambda value:
                value is not None and value <= cutoff
            )
        ].copy()

    def annual_boundary(
        self,
        ticker,
        fiscal_year,
        as_of,
    ):

        calendar = FinancialFiscalCalendar(
            self.eligible_facts(as_of)
        )

        matches = [

            year

            for year in calendar.boundaries.get(
                ticker, []
            )

            if year.fiscal_year == fiscal_year
        ]

        if len(matches) != 1:

            return None

        return matches[0]

    def quarter_boundaries(
        self,
        ticker,
        fiscal_year,
        as_of,
    ):

        quarters = discover_quarters(
            self.store.facts,
            as_of,
        )

        return [

            quarter

            for quarter in quarters

            if (
                quarter["ticker"] == ticker

                and quarter["fiscal_year"]
                == fiscal_year
            )
        ]

    def annual_fact(self, request):

        boundary = self.annual_boundary(

            request.ticker,

            request.fiscal_year,

            request.as_of,
        )

        if boundary is None:

            return None

        return self.store.retrieve(

            FinancialFactRequest(

                ticker=request.ticker,

                metric=request.metric,

                start_date=boundary.start_date,

                end_date=boundary.end_date,

                as_of=request.as_of,

                policy=request.policy,
            )
        )

    def reconstruct_quarters(self, request):

        boundaries = self.quarter_boundaries(

            request.ticker,

            request.fiscal_year,

            request.as_of,
        )

        results = []

        for boundary in boundaries:

            payload = {

                key: value

                for key, value in boundary.items()

                if key != "fiscal_year"
            }

            results.append(

                self.quarterly.reconstruct(

                    QuarterlyFinancialRequest(

                        **payload,

                        metric=request.metric,

                        as_of=request.as_of,

                        policy=request.policy,
                    )
                )
            )

        return results

    def reconcile(self, request):

        if request.metric not in ADDITIVE_METRICS:

            raise ValueError(
                "Reconciliation requires an additive metric"
            )

        annual = self.annual_fact(request)

        if annual is None:

            return None

        quarters = self.reconstruct_quarters(
            request
        )

        return self.reconciliation.reconcile(

            request.fiscal_year,

            annual,

            quarters,
        )

    @staticmethod
    def is_reconciled(result):

        return (

            result is not None

            and result.status in {

                ReconciliationStatus.EXACT,

                ReconciliationStatus.WITHIN_TOLERANCE,
            }
        )
