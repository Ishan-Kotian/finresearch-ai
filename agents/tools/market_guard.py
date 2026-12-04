import hashlib
import json
import time

from agents.market_security_schemas import (
    GuardedMarketResult,
)

from agents.tools.market_output_guard import (
    validate_market_output,
)

from market.tools.serialization import normalize_json


ALLOWED_MARKET_TOOLS = frozenset({
    "get_market_history",
    "calculate_market_performance",
    "get_technical_indicators",
    "compare_market_performance",
    "calculate_correlation_matrix",
    "analyze_portfolio_risk",
    "calculate_relative_performance",
})


def market_call_fingerprint(name, arguments):

    canonical = json.dumps(
        {
            "name": name,
            "arguments": normalize_json(arguments),
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()


class MarketToolGuard:

    def __init__(self, registry):

        self.registry = registry

    def execute(self, name, arguments, session):

        started = time.perf_counter()

        context = session.context

        executed = False

        def finish(
            status,
            data=None,
            warnings=None,
            limitations=None,
            payload_bytes=0,
        ):

            if status == "blocked":
                session.blocked_calls += 1

            return GuardedMarketResult(
                tool_name=str(name),
                status=status,
                executed=executed,
                data=data or {},
                warnings=warnings or [],
                limitations=limitations or [],
                payload_bytes=payload_bytes,
                latency_ms=(
                    time.perf_counter() - started
                ) * 1000,
            )

        if session.attempted_calls >= context.max_tool_calls:

            return finish(
                "blocked",
                warnings=["Tool call budget exhausted"],
            )

        session.attempted_calls += 1

        if (
            not isinstance(name, str)
            or name not in ALLOWED_MARKET_TOOLS
            or name not in self.registry.tools
        ):

            return finish(
                "blocked",
                warnings=["Unauthorized market tool"],
            )

        if not isinstance(arguments, dict):

            return finish(
                "blocked",
                warnings=["Arguments must be a dictionary"],
            )

        try:

            raw = normalize_json(arguments)

            if raw.get("as_of") != context.as_of.isoformat():

                raise ValueError(
                    "Information cutoff differs from trusted request"
                )

            definition = self.registry.tools[name]

            validated = definition.input_schema.model_validate(
                raw
            )

            normalized = normalize_json(
                validated.model_dump(mode="python")
            )

            if normalized["as_of"] != context.as_of.isoformat():

                raise ValueError(
                    "Normalized cutoff mismatch"
                )

            requested = set(
                normalized.get("tickers", [])
            )

            if normalized.get("ticker"):
                requested.add(normalized["ticker"])

            if not requested:

                raise ValueError(
                    "Missing company scope"
                )

            if not requested.issubset(context.tickers):

                raise ValueError(
                    "Unauthorized company scope"
                )

            benchmark = normalized.get(
                "benchmark_ticker"
            )

            if benchmark is not None:

                if benchmark not in requested:

                    raise ValueError(
                        "Unauthorized benchmark"
                    )

            weights = normalized.get("weights")

            if weights is not None:

                if set(weights) != requested:

                    raise ValueError(
                        "Portfolio weights differ from requested universe"
                    )

            fingerprint = market_call_fingerprint(
                name,
                normalized,
            )

            if fingerprint in session.seen_calls:

                session.duplicate_calls += 1

                raise ValueError(
                    "Duplicate market tool call"
                )

            session.seen_calls.add(fingerprint)

        except Exception as exc:

            return finish(
                "blocked",
                warnings=[str(exc)],
            )

        try:

            executed = True

            session.executed_calls += 1

            result = self.registry.execute(
                name,
                normalized,
            )

            status = getattr(
                result.status,
                "value",
                result.status,
            )

            if status not in {"success", "partial"}:

                return finish(
                    status,
                    warnings=result.warnings,
                    limitations=result.limitations,
                )

        except Exception:

            return finish(
                "failed",
                warnings=["Market tool execution failed"],
            )

        try:

            if result.tool_name != name:

                raise ValueError(
                    "Returned tool identity mismatch"
                )

            payload = validate_market_output(
                result.data,
                normalized,
                context.as_of,
            )

            encoded = json.dumps(
                payload,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")

            if len(encoded) > context.max_payload_bytes:

                raise ValueError(
                    "Market payload exceeds security limit"
                )

        except Exception as exc:

            return finish(
                "blocked",
                warnings=[str(exc)],
            )

        return finish(
            status,
            data=payload,
            warnings=result.warnings,
            limitations=result.limitations,
            payload_bytes=len(encoded),
        )
