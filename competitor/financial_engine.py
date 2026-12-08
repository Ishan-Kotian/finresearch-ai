import logging
import time

from competitor.schemas import (
    FinancialPeerRequest,
)

from competitor.financial_schemas import (
    FinancialPeerValue,
    FinancialPeerResponse,
)

from competitor.financial_calculations import (
    calculate_metric,
)

from competitor.metric_registry import (
    COMPETITOR_METRICS,
)

from competitor.peer_statistics import (
    summarize_metric,
)

from competitor.taxonomy import (
    CompetitorStatus,
)

from risk.financial_engine import (
    FinancialRiskEngine,
    make_evidence,
)


logger = logging.getLogger(__name__)


PRIOR_INPUTS = {
    "revenue_growth": ("revenue",),

    "net_income_growth": ("net_income",),

    "return_on_assets": ("total_assets",),
}


class FinancialPeerEngine:

    def __init__(self, store=None):

        self.financial = FinancialRiskEngine(
            store=store
        )

    def analyze_company(self, ticker, request):

        current_period, prior_period = (
            self.financial.resolve_periods(
                ticker,
                request,
            )
        )

        cache = {}

        values = []

        evidence = {}

        warnings = []

        def retrieve(metric, period, prior=False):

            key = (metric, prior)

            if key not in cache:

                cache[key] = self.financial.retrieve_fact(
                    ticker,
                    metric,
                    period,
                    request.as_of,
                )

            source, warning = cache[key]

            if warning:

                warnings.append(
                    f"{ticker} {metric}: {warning}"
                )

            if source is not None:

                if source.form not in {
                    "10-K",
                    "10-K/A",
                    "10-Q",
                    "10-Q/A",
                }:

                    raise ValueError(
                        "Unsupported financial filing form"
                    )

            return source

        for metric in request.metrics:

            spec = COMPETITOR_METRICS[metric]

            current = {}

            prior = {}

            sources = []

            missing = []

            for input_name in spec.inputs:

                source = retrieve(
                    input_name,
                    current_period,
                )

                if source is None:

                    missing.append(input_name)

                else:

                    current[input_name] = source.value

                    sources.append(source)

            for input_name in PRIOR_INPUTS.get(
                metric,
                (),
            ):

                source = retrieve(
                    input_name,
                    prior_period,
                    prior=True,
                )

                if source is None:

                    missing.append(
                        f"prior_{input_name}"
                    )

                else:

                    prior[input_name] = source.value

                    sources.append(source)

                    current_source = cache[
                        (input_name, False)
                    ][0]

                    if (
                        current_source is not None
                        and current_source.xbrl_concept
                        != source.xbrl_concept
                    ):

                        missing.append(
                            f"concept_mismatch:{input_name}"
                        )

            if spec.requires_prior_year:

                if (
                    current_period is not None
                    and prior_period is not None
                    and abs(
                        current_period.duration_days
                        - prior_period.duration_days
                    ) > 7
                ):

                    missing.append(
                        "incompatible_annual_durations"
                    )

            value = None

            reason = None

            evidence_ids = []

            if missing:

                reason = (
                    "Missing or incompatible inputs: "
                    + ", ".join(missing)
                )

            else:

                value = calculate_metric(
                    metric,
                    current,
                    prior,
                )

                if value is None:

                    reason = (
                        "Undefined financial calculation"
                    )

            if value is not None:

                if not value.is_finite():

                    raise ValueError(
                        "Nonfinite calculation"
                    )

                for source in sources:

                    item = make_evidence(source)

                    evidence[item.evidence_id] = item

                    evidence_ids.append(
                        item.evidence_id
                    )

            values.append(
                FinancialPeerValue(
                    ticker=ticker,
                    metric=metric,
                    unit=spec.unit,
                    value=value,

                    period_start=(
                        current_period.start_date
                        if current_period else None
                    ),

                    period_end=(
                        current_period.end_date
                        if current_period else None
                    ),

                    prior_period_start=(
                        prior_period.start_date
                        if prior_period
                        and spec.requires_prior_year
                        else None
                    ),

                    prior_period_end=(
                        prior_period.end_date
                        if prior_period
                        and spec.requires_prior_year
                        else None
                    ),

                    evidence_ids=list(
                        dict.fromkeys(evidence_ids)
                    ),

                    reason=reason,
                )
            )

        return values, evidence, warnings

    def analyze(self, request):

        started = time.perf_counter()

        request = FinancialPeerRequest.model_validate(
            request.model_dump(mode="python")
        )

        values = []

        evidence = {}

        warnings = []

        try:

            for ticker in request.tickers:

                items, sources, messages = (
                    self.analyze_company(
                        ticker,
                        request,
                    )
                )

                values.extend(items)

                evidence.update(sources)

                warnings.extend(messages)

            summaries = [

                summarize_metric(
                    metric,
                    [
                        item
                        for item in values
                        if item.metric == metric
                    ],
                )

                for metric in request.metrics
            ]

            available = sum(
                item.value is not None
                for item in values
            )

            expected = (
                len(request.tickers)
                * len(request.metrics)
            )

            coverage = available / expected

            if available == 0:

                status = CompetitorStatus.UNAVAILABLE

            elif (
                coverage == 1
                and all(
                    item.comparable
                    for item in summaries
                )
            ):

                status = CompetitorStatus.SUCCESS

            else:

                status = CompetitorStatus.PARTIAL

            return FinancialPeerResponse(
                request=request,
                status=status,
                values=values,
                summaries=summaries,
                evidence=list(evidence.values()),
                coverage_ratio=coverage,
                warnings=list(
                    dict.fromkeys(warnings)
                ),
                latency_ms=(
                    time.perf_counter() - started
                ) * 1000,
            )

        except Exception as error:

            logger.exception(
                "Financial peer comparison failed"
            )

            return FinancialPeerResponse(
                request=request,
                status=CompetitorStatus.FAILED,
                coverage_ratio=0,
                warnings=[
                    "Financial comparison failed: "
                    + type(error).__name__
                ],
                latency_ms=(
                    time.perf_counter() - started
                ) * 1000,
            )
