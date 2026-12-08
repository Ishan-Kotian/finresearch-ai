import json
import re

from datetime import date
from decimal import Decimal

from risk.unified_schemas import UnifiedRiskResponse

from risk.scenario_schemas import (
    FinancialScenarioResponse,
    PortfolioScenarioResponse,
)

from risk.scenario_calculations import (
    calculate_financial_stress,
    calculate_portfolio_stress,
)

from agents.tools.risk_router import (
    select_engine,
    build_assessment_request,
    build_financial_scenario_request,
    build_portfolio_request,
)

from agents.risk_settings import (
    MAX_RISK_PAYLOAD_BYTES,
)


class RiskIntegrityError(ValueError):

    pass


def require(condition, message):

    if not condition:
        raise RiskIntegrityError(message)


def validate_historical_output(raw, request):

    require(
        isinstance(raw, dict),
        "Invalid historical response",
    )

    expected_fields = {
        "request",
        "initial_value",
        "stressed_value",
        "portfolio_return",
        "profit_loss",
        "loss_contributions",
        "scenario_type",
        "version",
        "sources",
        "as_of",
        "limitations",
    }

    require(
        set(raw) == expected_fields,
        "Unexpected historical output fields",
    )

    require(
        raw["scenario_type"] == "historical_replay",
        "Invalid historical scenario type",
    )

    require(
        date.fromisoformat(raw["as_of"])
        == request.as_of,
        "Historical cutoff mismatch",
    )

    sources = raw["sources"]

    require(
        isinstance(sources, list)
        and len(sources) == len(request.tickers),
        "Historical evidence coverage mismatch",
    )

    seen = set()

    windows = set()

    hashes = set()

    shocks = {}

    source_fields = {
        "ticker",
        "first_observation",
        "last_observation",
        "observations",
        "first_adjusted_price",
        "last_adjusted_price",
        "historical_return",
        "dataset_sha256",
    }

    for source in sources:

        require(
            isinstance(source, dict)
            and set(source) == source_fields,
            "Invalid historical source",
        )

        ticker = source["ticker"]

        require(
            ticker in request.tickers
            and ticker not in seen,
            "Historical scope violation",
        )

        seen.add(ticker)

        first_date = date.fromisoformat(
            source["first_observation"]
        )

        last_date = date.fromisoformat(
            source["last_observation"]
        )

        require(
            request.start_date
            <= first_date
            < last_date
            <= request.end_date
            <= request.as_of,
            "Historical observation cutoff violation",
        )

        observations = source["observations"]

        require(
            type(observations) is int
            and observations >= 2
            and observations
            <= (last_date - first_date).days + 1,
            "Invalid observation count",
        )

        windows.add((
            first_date,
            last_date,
            observations,
        ))

        digest = source["dataset_sha256"]

        require(
            isinstance(digest, str)
            and re.fullmatch(
                r"[0-9a-f]{64}",
                digest,
            ) is not None,
            "Invalid dataset fingerprint",
        )

        hashes.add(digest)

        first_price = Decimal(
            source["first_adjusted_price"]
        )

        last_price = Decimal(
            source["last_adjusted_price"]
        )

        require(
            first_price.is_finite()
            and last_price.is_finite()
            and first_price > 0
            and last_price > 0,
            "Invalid historical price",
        )

        historical_return = (
            last_price / first_price
            - Decimal("1")
        )

        require(
            historical_return
            == Decimal(source["historical_return"]),
            "Historical return mismatch",
        )

        shocks[ticker] = historical_return

    require(
        len(windows) == 1,
        "Historical windows are misaligned",
    )

    require(
        len(hashes) == 1,
        "Historical dataset mismatch",
    )

    require(
        seen == set(request.tickers),
        "Incomplete historical scope",
    )

    portfolio_payload = {
        key: value
        for key, value in raw.items()
        if key not in {
            "sources",
            "as_of",
            "limitations",
        }
    }

    portfolio_payload["scenario_type"] = (
        "hypothetical"
    )

    actual = PortfolioScenarioResponse.model_validate(
        portfolio_payload
    )

    require(
        actual.request.weights == request.weights,
        "Historical weight mismatch",
    )

    require(
        actual.request.initial_value
        == request.portfolio_value,
        "Historical capital mismatch",
    )

    require(
        actual.request.shocks == shocks,
        "Historical shock mismatch",
    )

    expected = calculate_portfolio_stress(
        actual.request
    )

    require(
        actual == expected,
        "Historical portfolio arithmetic mismatch",
    )

    require(
        isinstance(raw["limitations"], list)
        and all(
            isinstance(item, str)
            for item in raw["limitations"]
        ),
        "Invalid historical limitations",
    )

    return "success", raw


def validate_risk_output(
    engine_name,
    raw,
    request,
):

    require(
        engine_name == select_engine(request.intent),
        "Engine identity mismatch",
    )

    if engine_name == "historical_replay":

        status, payload = validate_historical_output(
            raw,
            request,
        )

    elif engine_name == "unified_risk":

        result = UnifiedRiskResponse.model_validate(
            raw.model_dump(mode="python")
        )

        require(
            result.request
            == build_assessment_request(request),
            "Unified risk request mismatch",
        )

        status = result.status.value

        payload = result.model_dump(mode="json")

    elif engine_name == "financial_stress":

        result = FinancialScenarioResponse.model_validate(
            raw.model_dump(mode="python")
        )

        require(
            result.request
            == build_financial_scenario_request(request),
            "Financial scenario request mismatch",
        )

        status = result.status

        if status in {"success", "partial"}:

            expected = calculate_financial_stress(
                result.baseline,
                request.assumptions,
            )

            require(
                result.impact == expected,
                "Financial scenario arithmetic mismatch",
            )

            required_metrics = {
                "revenue",
                "operating_income",
            }

            if result.baseline.current_assets is not None:

                required_metrics.add("current_assets")

            if result.baseline.current_liabilities is not None:

                required_metrics.add(
                    "current_liabilities"
                )

            evidence_values = {}

            for item in result.evidence:

                metric = item.metadata.get("metric")

                require(
                    metric in required_metrics
                    and metric not in evidence_values,
                    "Unexpected financial evidence",
                )

                require(
                    item.metadata.get("unit") == "USD",
                    "Financial evidence unit mismatch",
                )

                evidence_values[metric] = Decimal(
                    item.metadata["value"]
                )

            require(
                set(evidence_values) == required_metrics,
                "Incomplete baseline evidence",
            )

            for metric in required_metrics:

                require(
                    evidence_values[metric]
                    == getattr(result.baseline, metric),
                    "Financial baseline evidence mismatch",
                )

        payload = result.model_dump(mode="json")

    elif engine_name == "portfolio_stress":

        result = PortfolioScenarioResponse.model_validate(
            raw.model_dump(mode="python")
        )

        expected_request = build_portfolio_request(
            request
        )

        require(
            result.request == expected_request,
            "Portfolio request mismatch",
        )

        expected = calculate_portfolio_stress(
            expected_request
        )

        require(
            result == expected,
            "Portfolio arithmetic mismatch",
        )

        status = "success"

        payload = result.model_dump(mode="json")

    else:

        raise RiskIntegrityError(
            "Unauthorized risk engine"
        )

    require(
        status in {
            "success",
            "partial",
            "unavailable",
            "blocked",
            "failed",
        },
        "Invalid engine status",
    )

    serialized = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
    ).encode("utf-8")

    require(
        len(serialized) <= MAX_RISK_PAYLOAD_BYTES,
        "Risk payload exceeds configured limit",
    )

    return status, payload, len(serialized)
