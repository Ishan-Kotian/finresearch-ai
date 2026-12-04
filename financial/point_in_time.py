import time

from pathlib import Path

import pandas as pd

from financial.calculations import to_decimal

from financial.metric_registry import get_metric

from financial.metric_schemas import MetricPeriodType

from financial.period_classifier import parse_date

from financial.point_in_time_schemas import (
    SelectionPolicy,
    FactStatus,
    FinancialFactRequest,
    FinancialFactVersion,
    FinancialFactResponse,
)


DEFAULT_PATH = Path(
    "data/financial/validated_facts.parquet"
)


REQUIRED_COLUMNS = {
    "ticker",
    "metric",
    "xbrl_concept",
    "value",
    "unit",
    "start_date",
    "end_date",
    "filed_date",
    "accession",
    "form",
    "source_url",
}


class PointInTimeFinancialStore:

    def __init__(self, facts):

        missing = REQUIRED_COLUMNS - set(facts.columns)

        if missing:
            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        self.facts = facts.copy()

        self.facts["ticker"] = (
            self.facts["ticker"]
            .str.strip()
            .str.upper()
        )

        self.facts["metric"] = (
            self.facts["metric"]
            .map(lambda value: get_metric(value).metric)
        )

        for column in [
            "start_date",
            "end_date",
            "filed_date",
        ]:

            self.facts[column] = (
                self.facts[column].map(parse_date)
            )

        if self.facts[
            ["end_date", "filed_date"]
        ].isna().any().any():

            raise ValueError(
                "Missing required reporting dates"
            )

        self.facts["value"] = (
            self.facts["value"].map(to_decimal)
        )

    @classmethod
    def from_parquet(cls, path=DEFAULT_PATH):

        return cls(pd.read_parquet(path))

    @staticmethod
    def build_version(row):

        return FinancialFactVersion(

            ticker=row["ticker"],

            metric=row["metric"],

            xbrl_concept=row["xbrl_concept"],

            value=row["value"],

            unit=row["unit"],

            start_date=parse_date(
                row["start_date"]
            ),

            end_date=row["end_date"],

            filed_date=row["filed_date"],

            accession=row["accession"],

            form=row["form"],

            source_url=row["source_url"],
        )

    def retrieve(self, request):

        started = time.perf_counter()

        definition = get_metric(request.metric)

        ticker = request.ticker.strip().upper()

        if (
            definition.period_type
            == MetricPeriodType.DURATION
            and request.start_date is None
        ):

            raise ValueError(
                "Duration metrics require start_date"
            )

        if (
            definition.period_type
            == MetricPeriodType.INSTANT
            and request.start_date is not None
        ):

            raise ValueError(
                "Instant metrics must not have start_date"
            )

        request = request.model_copy(
            update={
                "ticker": ticker,
                "metric": definition.metric,
            }
        )

        df = self.facts

        mask = (

            (df["ticker"] == ticker)

            & (df["metric"] == definition.metric)

            & (df["unit"] == definition.unit)

            & (
                df["xbrl_concept"]
                .isin(definition.concepts)
            )

            & (df["end_date"] == request.end_date)

            & (df["filed_date"] <= request.as_of)

            & (df["end_date"] <= request.as_of)

        )

        if request.start_date is None:

            mask &= df["start_date"].isna()

        else:

            mask &= (
                df["start_date"] == request.start_date
            )

        eligible = df.loc[mask].copy()

        result = FinancialFactResponse(

            request=request,

            status=FactStatus.NOT_FOUND,
        )

        if eligible.empty:

            result.warnings.append(
                "No eligible disclosure for the "
                "requested period and information cutoff"
            )

            result.latency_ms = (
                time.perf_counter() - started
            ) * 1000

            return result

        eligible = eligible.drop_duplicates(
            subset=[
                "ticker",
                "metric",
                "xbrl_concept",
                "value",
                "unit",
                "start_date",
                "end_date",
                "filed_date",
                "accession",
                "form",
                "source_url",
            ]
        )

        eligible = eligible.sort_values(
            [
                "filed_date",
                "accession",
                "xbrl_concept",
                "source_url",
            ]
        )

        history = [
            self.build_version(row)
            for row in eligible.to_dict("records")
        ]

        distinct_values = {
            version.value
            for version in history
        }

        result.history = history

        result.eligible_disclosures = len(history)

        result.distinct_values = len(distinct_values)

        result.repeated_disclosures = (
            len(history) - len(distinct_values)
        )

        result.value_changed = (
            len(distinct_values) > 1
        )

        result.first_available_date = (
            history[0].filed_date
        )

        result.latest_available_date = (
            history[-1].filed_date
        )

        if request.policy == (
            SelectionPolicy.FIRST_AVAILABLE
        ):

            selected_date = (
                result.first_available_date
            )

        else:

            selected_date = (
                result.latest_available_date
            )

        candidates = [

            version

            for version in history

            if version.filed_date == selected_date
        ]

        candidate_values = {
            version.value
            for version in candidates
        }

        if len(candidate_values) != 1:

            result.status = FactStatus.CONFLICTING

            result.warnings.append(
                "Multiple financial values exist "
                "on the selected filing date"
            )

        else:

            result.selected = candidates[0]

            result.status = FactStatus.FOUND

        if result.value_changed:

            result.warnings.append(
                "Historical disclosures contain "
                "different values. A revision or "
                "concept change may have occurred."
            )

        if len({
            version.xbrl_concept
            for version in history
        }) > 1:

            result.warnings.append(
                "Multiple XBRL concepts contribute "
                "to this metric's disclosure history"
            )

        result.latency_ms = (
            time.perf_counter() - started
        ) * 1000

        return result
