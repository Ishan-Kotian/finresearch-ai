import hashlib
import math
import time

from datetime import timedelta
from urllib.parse import urlparse

from financial.point_in_time import (
    PointInTimeFinancialStore,
)

from financial.point_in_time_schemas import (
    FinancialFactRequest,
    FactStatus,
)

from financial.fiscal_calendar import (
    FinancialFiscalCalendar,
)

from financial.metric_registry import get_metric

from financial.metric_schemas import MetricPeriodType

from risk.financial_specs import (
    FINANCIAL_RISK_SPECS,
    FINANCIAL_CATEGORIES,
)

from risk.schemas import (
    RiskEvidence,
    RiskIndicator,
    RiskCoverage,
    RiskAssessmentResponse,
)

from risk.taxonomy import (
    RiskSeverity,
    RiskStatus,
    RiskEvidenceType,
)

from risk.thresholds import (
    THRESHOLDS,
    classify_risk,
)


def is_sec_source(url):

    try:

        parsed = urlparse(url)

        return (
            parsed.scheme == "https"
            and parsed.netloc.lower() in {
                "sec.gov",
                "www.sec.gov",
            }
            and parsed.path.startswith("/Archives/")
        )

    except (ValueError, TypeError):

        return False


def make_evidence_id(source):

    key = "|".join([
        source.ticker,
        source.metric,
        source.accession,
        str(source.start_date),
        str(source.end_date),
        str(source.filed_date),
        str(source.value),
        source.unit,
        source.xbrl_concept,
        source.source_url,
    ])

    digest = hashlib.sha256(
        key.encode("utf-8")
    ).hexdigest()

    return f"FIN-{digest[:32]}"


def make_evidence(source):

    return RiskEvidence(
        evidence_id=make_evidence_id(source),
        ticker=source.ticker,
        source_type=RiskEvidenceType.FINANCIAL,
        source_name="SEC XBRL Company Facts",
        observation_date=source.end_date,
        available_date=source.filed_date,
        source_url=source.source_url,
        source_reference=source.accession,
        metadata={
            "metric": source.metric,
            "value": str(source.value),
            "unit": source.unit,
            "xbrl_concept": source.xbrl_concept,
            "start_date": (
                source.start_date.isoformat()
                if source.start_date else None
            ),
            "end_date": source.end_date.isoformat(),
            "form": source.form,
            "selection_policy": "latest_available",
        },
    )


class FinancialRiskEngine:

    def __init__(self, store=None):

        self.store = (
            store
            if store is not None
            else PointInTimeFinancialStore.from_parquet()
        )

    def resolve_periods(self, ticker, request):

        if request.fiscal_year is None:

            return None, None

        eligible = self.store.facts.loc[
            (self.store.facts["ticker"] == ticker)
            & (
                self.store.facts["filed_date"]
                <= request.as_of
            )
            & (
                self.store.facts["end_date"]
                <= request.as_of
            )
        ]

        calendar = FinancialFiscalCalendar(
            eligible
        )

        current = calendar.get_year(
            ticker,
            request.fiscal_year,
        )

        previous = calendar.get_year(
            ticker,
            request.fiscal_year - 1,
        )

        if current is None:

            return None, None

        if current.end_date > request.as_of:

            return None, None

        # The financial fiscal-year period is separate
        # from the requested market analysis window.

        if previous is not None:

            if (
                previous.end_date + timedelta(days=1)
                != current.start_date
            ):

                previous = None

        return current, previous

    def retrieve_fact(
        self,
        ticker,
        metric,
        period,
        as_of,
    ):

        if period is None:

            return None, "Fiscal period unavailable"

        try:

            definition = get_metric(metric)

        except ValueError:

            return None, (
                f"{metric} is not registered "
                "in the financial dataset"
            )

        is_instant = (
            definition.period_type
            == MetricPeriodType.INSTANT
        )

        start_date = (
            None if is_instant
            else period.start_date
        )

        result = self.store.retrieve(
            FinancialFactRequest(
                ticker=ticker,
                metric=metric,
                start_date=start_date,
                end_date=period.end_date,
                as_of=as_of,
            )
        )

        if (
            result.status != FactStatus.FOUND
            or result.selected is None
        ):

            return None, (
                f"{metric}: {result.status.value}"
            )

        source = result.selected

        if (
            source.ticker != ticker
            or source.metric != metric
            or source.start_date != start_date
            or source.end_date != period.end_date
            or source.filed_date > as_of
            or source.end_date > as_of
            or source.filed_date < source.end_date
            or source.unit != "USD"
            or source.xbrl_concept not in definition.concepts
            or not source.value.is_finite()
            or not is_sec_source(source.source_url)
            or not source.accession
        ):

            raise ValueError(
                f"Financial evidence integrity violation: {metric}"
            )

        warning = "; ".join(result.warnings)

        return source, warning

    def analyze_company(self, ticker, request):

        current, previous = self.resolve_periods(
            ticker,
            request,
        )

        cache = {}

        indicators = []

        evidence = {}

        warnings = []

        if current is None:

            warnings.append(
                f"{ticker}: requested fiscal year unavailable"
            )

        for spec in FINANCIAL_RISK_SPECS:

            if spec.category not in request.categories:

                continue

            sources = []

            missing = []

            for key in spec.inputs:

                is_prior = key.startswith("prior_")

                metric = (
                    key.removeprefix("prior_")
                    if is_prior else key
                )

                period = (
                    previous if is_prior
                    else current
                )

                if key not in cache:

                    cache[key] = self.retrieve_fact(
                        ticker,
                        metric,
                        period,
                        request.as_of,
                    )

                source, warning = cache[key]

                if warning:

                    warnings.append(
                        f"{ticker} {key}: {warning}"
                    )

                if source is None:

                    missing.append(key)

                else:

                    sources.append(source)

            indicator_id = f"{ticker}:{spec.name}"

            if missing:

                indicators.append(
                    RiskIndicator(
                        indicator_id=indicator_id,
                        ticker=ticker,
                        category=spec.category,
                        name=spec.name,
                        severity=RiskSeverity.UNASSESSED,
                        rationale=(
                            "Missing or conflicting inputs: "
                            + ", ".join(missing)
                        ),
                    )
                )

                continue

            raw_value = spec.calculation(
                *[source.value for source in sources]
            )

            value = (
                float(raw_value)
                if raw_value is not None
                else None
            )

            if value is not None and not math.isfinite(value):

                value = None

            policy = THRESHOLDS[spec.name]

            severity = classify_risk(
                value,
                policy,
            )

            evidence_ids = []

            for source in sources:

                item = make_evidence(source)

                evidence[item.evidence_id] = item

                evidence_ids.append(
                    item.evidence_id
                )

            evidence_ids = list(
                dict.fromkeys(evidence_ids)
            )

            if severity == RiskSeverity.UNASSESSED:

                rationale = (
                    "Calculation undefined or "
                    "outside configured indicator domain"
                )

            else:

                rationale = (
                    f"Formula: {spec.formula}. "
                    f"Observed ratio: {value:.6f}. "
                    f"Classification: {severity.value}. "
                    f"Policy: {policy.version}."
                )

            indicators.append(
                RiskIndicator(
                    indicator_id=indicator_id,
                    ticker=ticker,
                    category=spec.category,
                    name=spec.name,
                    value=value,
                    unit="ratio",
                    severity=severity,
                    rationale=rationale,
                    evidence_ids=evidence_ids,
                    policy_version=policy.version,
                )
            )

        return (
            indicators,
            list(evidence.values()),
            list(dict.fromkeys(warnings)),
        )

    def analyze(self, request):

        started = time.perf_counter()

        # Create a validated domain-specific request
        # without mutating the original request.

        categories = [
            category
            for category in request.categories
            if category in FINANCIAL_CATEGORIES
        ]

        if not categories:

            raise ValueError(
                "No financial risk categories requested"
            )

        request = type(request).model_validate({
            **request.model_dump(mode="python"),
            "categories": categories,
        })

        requested = (
            len(request.tickers)
            * len(categories)
        )

        indicators = []

        evidence = {}

        warnings = []

        status = RiskStatus.UNAVAILABLE

        try:

            for ticker in request.tickers:

                items, sources, messages = (
                    self.analyze_company(
                        ticker,
                        request,
                    )
                )

                indicators.extend(items)

                warnings.extend(messages)

                for item in sources:

                    evidence[item.evidence_id] = item

            assessed_pairs = {
                (item.ticker, item.category)
                for item in indicators
                if item.severity != RiskSeverity.UNASSESSED
            }

            assessed = len(assessed_pairs)

            if assessed == 0:

                status = RiskStatus.UNAVAILABLE

            elif (
                assessed == requested
                and all(
                    item.severity != RiskSeverity.UNASSESSED
                    for item in indicators
                )
            ):

                status = RiskStatus.SUCCESS

            else:

                status = RiskStatus.PARTIAL

        except Exception as exc:

            # Fail closed: never publish a partially
            # accumulated result after an integrity failure.

            indicators = []

            evidence = {}

            assessed = 0

            status = RiskStatus.FAILED

            warnings.append(
                f"Financial risk execution failed: "
                f"{type(exc).__name__}"
            )

        coverage = RiskCoverage(
            requested=requested,
            assessed=assessed,
            unassessed=requested - assessed,
            coverage_ratio=assessed / requested,
        )

        return RiskAssessmentResponse(
            request=request,
            status=status,
            indicators=indicators,
            evidence=list(evidence.values()),
            coverage=coverage,
            warnings=list(dict.fromkeys(warnings)),
            latency_ms=(
                time.perf_counter() - started
            ) * 1000,
        )
