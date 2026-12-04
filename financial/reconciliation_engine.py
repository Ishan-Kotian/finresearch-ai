from decimal import Decimal
from datetime import timedelta

from financial.quarterly_engine import ADDITIVE_METRICS

from financial.quarterly_schemas import QuarterlyStatus

from financial.point_in_time_schemas import FactStatus

from financial.reconciliation_schemas import (
    ReconciliationResult,
    ReconciliationStatus,
)


AVAILABLE = {
    QuarterlyStatus.REPORTED,
    QuarterlyStatus.DERIVED,
}


class FinancialReconciliationEngine:

    def __init__(
        self,
        absolute_tolerance=Decimal("1000"),
        relative_tolerance=Decimal("0.000001"),
    ):

        self.absolute_tolerance = Decimal(
            str(absolute_tolerance)
        )

        self.relative_tolerance = Decimal(
            str(relative_tolerance)
        )

        if (
            not self.absolute_tolerance.is_finite()
            or not self.relative_tolerance.is_finite()
            or self.absolute_tolerance < 0
            or self.relative_tolerance < 0
        ):

            raise ValueError("Invalid tolerance")

    def reconcile(
        self,
        fiscal_year,
        annual,
        quarters,
    ):

        request = annual.request

        result = ReconciliationResult(
            ticker=request.ticker,
            fiscal_year=fiscal_year,
            metric=request.metric,
            as_of=request.as_of,
            status=ReconciliationStatus.INCOMPLETE,
        )

        def incompatible(message):

            result.status = (
                ReconciliationStatus.INCOMPATIBLE
            )

            result.warnings.append(message)

            return result

        if request.metric not in ADDITIVE_METRICS:

            return incompatible(
                "Metric is not additive"
            )

        if (
            annual.status != FactStatus.FOUND
            or annual.selected is None
        ):

            result.warnings.append(
                "Annual disclosure unavailable"
            )

            return result

        result.annual_value = annual.selected.value

        result.sources.append(annual.selected)

        seen = set()

        for quarter in quarters:

            q = quarter.request

            if (
                q.ticker != request.ticker
                or q.metric != request.metric
                or q.as_of != request.as_of
                or q.policy != request.policy
                or q.fiscal_year_start
                != request.start_date
                or quarter.unit != annual.selected.unit
            ):

                return incompatible(
                    "Quarterly metadata mismatch"
                )

            if q.quarter in seen:

                return incompatible(
                    "Duplicate fiscal quarter"
                )

            seen.add(q.quarter)

            if (
                q.quarter_start < request.start_date
                or q.quarter_end > request.end_date
            ):

                return incompatible(
                    "Quarter lies outside annual period"
                )

            if (
                quarter.status in AVAILABLE
                and quarter.value is not None
            ):

                result.quarterly_values[
                    q.quarter
                ] = quarter.value

                result.sources.extend(quarter.sources)

        result.available_quarters = len(
            result.quarterly_values
        )

        if any(
            source.filed_date > request.as_of
            for source in result.sources
        ):

            return incompatible(
                "Future disclosure detected"
            )

        if result.available_quarters != 4:

            result.warnings.append(
                "Four available quarters required"
            )

            return result

        ordered = sorted(
            quarters,
            key=lambda item: item.request.quarter,
        )

        if [
            item.request.quarter
            for item in ordered
        ] != [1, 2, 3, 4]:

            return incompatible(
                "Invalid fiscal quarter sequence"
            )

        if (
            ordered[0].request.quarter_start
            != request.start_date
            or ordered[-1].request.quarter_end
            != request.end_date
        ):

            return incompatible(
                "Annual and quarterly boundaries differ"
            )

        for previous, current in zip(
            ordered, ordered[1:]
        ):

            if (
                previous.request.quarter_end
                + timedelta(days=1)
                != current.request.quarter_start
            ):

                return incompatible(
                    "Quarterly gap or overlap detected"
                )

        result.quarterly_sum = sum(
            result.quarterly_values.values(),
            Decimal("0"),
        )

        result.difference = (
            result.annual_value
            - result.quarterly_sum
        )

        result.absolute_difference = abs(
            result.difference
        )

        if result.annual_value != 0:

            result.relative_difference_percent = (
                result.absolute_difference
                / abs(result.annual_value)
                * Decimal("100")
            )

        result.tolerance = max(
            self.absolute_tolerance,
            abs(result.annual_value)
            * self.relative_tolerance,
        )

        if result.difference == 0:

            result.status = (
                ReconciliationStatus.EXACT
            )

        elif (
            result.absolute_difference
            <= result.tolerance
        ):

            result.status = (
                ReconciliationStatus.WITHIN_TOLERANCE
            )

        else:

            result.status = (
                ReconciliationStatus.MISMATCH
            )

            result.warnings.append(
                "Quarterly sum differs from annual disclosure"
            )

        if annual.value_changed:

            result.warnings.append(
                "Annual disclosure has changed historical values"
            )

        if len({
            source.xbrl_concept
            for source in result.sources
        }) > 1:

            result.warnings.append(
                "Multiple XBRL concepts used"
            )

        if any(
            quarter.status == QuarterlyStatus.DERIVED
            for quarter in quarters
        ):

            result.warnings.append(
                "Includes derived quarters; reconciliation "
                "is not independent validation"
            )

        return result
