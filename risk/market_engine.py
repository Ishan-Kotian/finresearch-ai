import math
import time

from dataclasses import dataclass

import numpy as np

from market import calculations as calc

from market.history_store import HistoricalMarketStore

from market.settings import MARKET_VALIDATED_PATH

from market.schemas import (
    MarketHistoryRequest,
    MarketStatus,
)

from risk.schemas import (
    RiskResearchRequest,
    RiskIndicator,
    RiskCoverage,
    RiskAssessmentResponse,
)

from risk.taxonomy import (
    RiskCategory,
    RiskSeverity,
    RiskStatus,
)

from risk.thresholds import (
    THRESHOLDS,
    classify_risk,
)

from risk.market_settings import (
    MARKET_RISK_CATEGORIES,
    MARKET_RISK_CONFIDENCE_LEVEL,
    MARKET_RISK_PRICE_TYPE,
    MIN_VOLATILITY_RETURNS,
    MIN_DRAWDOWN_RETURNS,
    MIN_TAIL_RISK_RETURNS,
    MARKET_RISK_LIMITATIONS,
)

from risk.market_calendar import (
    MarketCalendarValidator,
)

from risk.market_evidence import (
    file_sha256,
    build_market_evidence,
)


class MarketRiskIntegrityError(ValueError):

    pass


@dataclass(frozen=True)
class MarketRiskSpec:

    name: str

    category: RiskCategory

    minimum_returns: int

    formula: str


MARKET_RISK_SPECS = (

    MarketRiskSpec(
        "annualized_volatility",
        RiskCategory.MARKET,
        MIN_VOLATILITY_RETURNS,
        "sample_std(returns) * sqrt(252)",
    ),

    MarketRiskSpec(
        "drawdown_magnitude",
        RiskCategory.MARKET,
        MIN_DRAWDOWN_RETURNS,
        "abs(min(price / running_peak - 1))",
    ),

    MarketRiskSpec(
        "historical_var",
        RiskCategory.TAIL_RISK,
        MIN_TAIL_RISK_RETURNS,
        "95% empirical loss quantile",
    ),

    MarketRiskSpec(
        "expected_shortfall",
        RiskCategory.TAIL_RISK,
        MIN_TAIL_RISK_RETURNS,
        "mean loss in worst 5% of return distribution",
    ),
)


class MarketRiskEngine:

    def __init__(
        self,
        store=None,
        calendar_validator=None,
    ):

        self.artifact_hash = None

        if store is None:

            before = file_sha256(
                MARKET_VALIDATED_PATH
            )

            self.store = (
                HistoricalMarketStore.from_parquet()
            )

            after = file_sha256(
                MARKET_VALIDATED_PATH
            )

            if before != after:

                raise MarketRiskIntegrityError(
                    "Dataset changed during loading"
                )

            self.artifact_hash = after

        else:

            self.store = store

        self.calendar_validator = (
            calendar_validator
            if calendar_validator is not None
            else MarketCalendarValidator()
        )

    @staticmethod
    def validate_history(history, request):

        if (
            history.request.model_dump()
            != request.model_dump()
        ):

            raise MarketRiskIntegrityError(
                "Returned request differs from trusted request"
            )

        rows = history.observations

        if len(rows) != history.total_observations:

            raise MarketRiskIntegrityError(
                "Observation count mismatch"
            )

        if not rows:

            raise MarketRiskIntegrityError(
                "Accepted history contains no observations"
            )

        dates = [
            row.date
            for row in rows
        ]

        if (
            history.first_observation != dates[0]
            or history.last_observation != dates[-1]
        ):

            raise MarketRiskIntegrityError(
                "Observation boundary mismatch"
            )

        for row in rows:

            if (
                row.ticker != request.ticker
                or row.date < request.start_date
                or row.date > request.end_date
                or row.date > request.as_of
            ):

                raise MarketRiskIntegrityError(
                    "Company scope or cutoff violation"
                )

            price = getattr(
                row,
                request.price_type.value,
            )

            if (
                price is None
                or not math.isfinite(price)
                or price <= 0
            ):

                raise MarketRiskIntegrityError(
                    "Invalid market price"
                )

        if any(
            current <= previous
            for previous, current in zip(
                dates,
                dates[1:],
            )
        ):

            raise MarketRiskIntegrityError(
                "Duplicate or unordered market observations"
            )

    @staticmethod
    def calculate_tail_risk(returns):

        # Coherent empirical VaR and ES convention.
        # Sort losses from largest to smallest.

        losses = np.sort(
            -np.asarray(returns, dtype=float)
        )[::-1]

        tail_mass = (
            len(losses)
            * (1 - MARKET_RISK_CONFIDENCE_LEVEL)
        )

        # Stabilize near-integer floating-point values.
        tail_mass = round(tail_mass, 12)

        if tail_mass < 5:

            return None, None

        whole = int(math.floor(tail_mass))

        fraction = tail_mass - whole

        weighted_sum = float(
            losses[:whole].sum()
        )

        if fraction > 0:

            weighted_sum += (
                fraction * losses[whole]
            )

        var_index = (
            math.ceil(tail_mass) - 1
        )

        var = float(
            losses[var_index]
        )

        es = weighted_sum / tail_mass

        if (
            not math.isfinite(var)
            or not math.isfinite(es)
            or es + 1e-12 < var
        ):

            raise MarketRiskIntegrityError(
                "Inconsistent tail-risk calculation"
            )

        return var, es

    @classmethod
    def calculate_metrics(cls, prices):

        returns = calc.daily_returns(
            prices
        )

        if not np.isfinite(returns).all():

            raise MarketRiskIntegrityError(
                "Nonfinite market returns"
            )

        count = len(returns)

        metrics = {
            spec.name: None
            for spec in MARKET_RISK_SPECS
        }

        if count >= MIN_VOLATILITY_RETURNS:

            metrics["annualized_volatility"] = (
                calc.annualized_volatility(returns)
            )

        if count >= MIN_DRAWDOWN_RETURNS:

            metrics["drawdown_magnitude"] = abs(
                calc.maximum_drawdown(prices)
            )

        if count >= MIN_TAIL_RISK_RETURNS:

            var, es = cls.calculate_tail_risk(
                returns
            )

            metrics["historical_var"] = var

            metrics["expected_shortfall"] = es

        for name, value in metrics.items():

            if value is not None:

                if not math.isfinite(value):

                    raise MarketRiskIntegrityError(
                        f"Nonfinite metric: {name}"
                    )

                metrics[name] = float(value)

        return metrics

    @staticmethod
    def unassessed_indicators(
        ticker,
        categories,
        reason,
    ):

        return [

            RiskIndicator(
                indicator_id=f"{ticker}:{spec.name}",
                ticker=ticker,
                category=spec.category,
                name=spec.name,
                severity=RiskSeverity.UNASSESSED,
                rationale=reason,
            )

            for spec in MARKET_RISK_SPECS

            if spec.category in categories
        ]

    def analyze_company(self, ticker, request):

        history_request = MarketHistoryRequest(
            ticker=ticker,
            start_date=request.start_date,
            end_date=request.end_date,
            as_of=request.as_of,
            price_type=MARKET_RISK_PRICE_TYPE,
        )

        history = self.store.retrieve(
            history_request
        )

        warnings = list(history.warnings)

        if history.status == MarketStatus.BLOCKED:

            raise MarketRiskIntegrityError(
                "Historical market request blocked"
            )

        if history.status == MarketStatus.FAILED:

            raise RuntimeError(
                "Historical market retrieval failed"
            )

        if history.status not in {
            MarketStatus.SUCCESS,
            MarketStatus.PARTIAL,
        }:

            return (
                self.unassessed_indicators(
                    ticker,
                    request.categories,
                    "Historical market data unavailable",
                ),
                [],
                warnings,
            )

        self.validate_history(
            history,
            history_request,
        )

        calendar_audit = (
            self.calendar_validator.audit(
                observed_dates=[
                    row.date
                    for row in history.observations
                ],
                start_date=request.start_date,
                end_date=request.end_date,
            )
        )

        if not calendar_audit.complete:

            reason = (
                "Incomplete exchange calendar: "
                f"{len(calendar_audit.missing_sessions)} "
                "missing sessions; "
                f"{len(calendar_audit.unexpected_sessions)} "
                "unexpected sessions"
            )

            warnings.append(reason)

            return (
                self.unassessed_indicators(
                    ticker,
                    request.categories,
                    reason,
                ),
                [],
                warnings,
            )

        if len(history.observations) < 2:

            return (
                self.unassessed_indicators(
                    ticker,
                    request.categories,
                    "Insufficient price observations",
                ),
                [],
                warnings,
            )

        prices = np.asarray([
            row.adj_close
            for row in history.observations
        ], dtype=float)

        metrics = self.calculate_metrics(
            prices
        )

        evidence = build_market_evidence(
            request=history_request,
            history=history,
            calendar_audit=calendar_audit,
            artifact_hash=self.artifact_hash,
        )

        indicators = []

        for spec in MARKET_RISK_SPECS:

            if spec.category not in request.categories:

                continue

            value = metrics[spec.name]

            policy = THRESHOLDS[spec.name]

            severity = classify_risk(
                value,
                policy,
            )

            if value is None:

                rationale = (
                    f"Requires at least "
                    f"{spec.minimum_returns} "
                    "return observations"
                )

            else:

                rationale = (
                    f"Formula: {spec.formula}. "
                    f"Historical ratio: {value:.6f}. "
                    f"Classification: {severity.value}."
                )

            indicators.append(
                RiskIndicator(
                    indicator_id=(
                        f"{ticker}:{spec.name}"
                    ),
                    ticker=ticker,
                    category=spec.category,
                    name=spec.name,
                    value=value,
                    unit="ratio",
                    severity=severity,
                    rationale=rationale,
                    evidence_ids=[
                        evidence.evidence_id
                    ],
                    policy_version=policy.version,
                )
            )

        return (
            indicators,
            [evidence],
            warnings,
        )

    def analyze(self, request):

        started = time.perf_counter()

        categories = [
            category
            for category in request.categories
            if category in MARKET_RISK_CATEGORIES
        ]

        if not categories:

            raise ValueError(
                "No market risk categories requested"
            )

        request = RiskResearchRequest.model_validate({
            **request.model_dump(mode="python"),
            "categories": categories,
        })

        requested = (
            len(request.tickers)
            * len(categories)
        )

        indicators = []

        evidence = []

        warnings = []

        assessed = 0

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

                evidence.extend(sources)

                warnings.extend(
                    f"{ticker}: {message}"
                    for message in messages
                )

            assessed = len({
                (item.ticker, item.category)
                for item in indicators
                if item.severity != RiskSeverity.UNASSESSED
            })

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

        except MarketRiskIntegrityError as error:

            indicators = []

            evidence = []

            assessed = 0

            status = RiskStatus.BLOCKED

            warnings.append(str(error))

        except Exception as error:

            indicators = []

            evidence = []

            assessed = 0

            status = RiskStatus.FAILED

            warnings.append(
                f"Market risk execution failed: "
                f"{type(error).__name__}"
            )

        return RiskAssessmentResponse(
            request=request,
            status=status,
            indicators=indicators,
            evidence=evidence,
            coverage=RiskCoverage(
                requested=requested,
                assessed=assessed,
                unassessed=requested - assessed,
                coverage_ratio=assessed / requested,
            ),
            warnings=list(dict.fromkeys(warnings)),
            limitations=list(MARKET_RISK_LIMITATIONS),
            latency_ms=(
                time.perf_counter() - started
            ) * 1000,
        )
