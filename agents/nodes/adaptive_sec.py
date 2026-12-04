import time

from uuid import uuid4

from research.entities import extract_tickers

from agents.nodes.sec_research import SECResearchAgent

from agents.sec_schemas import SECResearchRequest

from agents.adaptive_sec_schemas import (
    AdaptiveSECResponse,
    AdaptiveSECTelemetry,
    SECResearchAttempt,
)

from agents.sec_aggregation import (
    aggregate_sec_results,
)

from agents.tools.sec_guard import (
    validate_sec_evidence,
)


class AdaptiveSECResearchAgent:

    def __init__(self, agent=None):

        self.agent = (
            agent if agent is not None
            else SECResearchAgent()
        )

    def research(self, request):

        started = time.perf_counter()

        request_id = uuid4().hex

        telemetry = AdaptiveSECTelemetry()

        explicit = set(request.tickers)

        inferred = set(
            extract_tickers(request.question)
        )

        tickers = sorted(explicit or inferred)

        response = AdaptiveSECResponse(

            request_id=request_id,

            question=request.question,

            tickers=tickers,

            as_of=request.as_of,

            status="insufficient_evidence",

            adaptive_telemetry=telemetry,
        )

        def finish():

            elapsed = (
                time.perf_counter() - started
            ) * 1000

            response.telemetry.total_latency_ms = elapsed

            response.adaptive_telemetry.total_latency_ms = (
                elapsed
            )

            return response

        if explicit and inferred - explicit:

            response.status = "clarification_required"

            response.warnings.append(
                "Conflicting company scope"
            )

            return finish()

        if not tickers:

            response.status = "clarification_required"

            response.warnings.append(
                "Please specify a supported company"
            )

            return finish()

        if (
            request.start_date
            and request.start_date > request.as_of
        ):

            response.status = "blocked"

            response.warnings.append(
                "Invalid research date range"
            )

            return finish()

        accepted = []

        warnings = []

        statuses = []

        for ticker in tickers:

            # Preserve the full original question for
            # single-company requests.

            if len(tickers) == 1:

                question = request.question

            else:

                question = (
                    f"What competitive or business risks "
                    f"does {ticker} disclose in its SEC filings?"
                )

                # Only decompose supported risk comparisons.
                # Other comparison types require clarification.

                original = request.question.lower()

                if "risk" not in original:

                    response.status = (
                        "clarification_required"
                    )

                    response.warnings.append(
                        "Multi-company decomposition "
                        "currently supports risk research only"
                    )

                    return finish()

                warnings.append(
                    "Company-specific risk research is "
                    "not a complete comparative analysis"
                )

            modes = (
                ["deep"]
                if request.mode == "deep"
                else ["fast", "deep"]
            )

            for mode in modes:

                child = SECResearchRequest(

                    question=question,

                    tickers=[ticker],

                    as_of=request.as_of,

                    start_date=request.start_date,

                    mode=mode,

                    top_k=request.top_k,
                )

                result = self.agent.research(child)

                statuses.append(
                    result.status.value
                )

                telemetry.total_attempts += 1

                if mode == "fast":

                    telemetry.fast_attempts += 1

                else:

                    telemetry.deep_attempts += 1

                telemetry.attempts.append(

                    SECResearchAttempt(

                        ticker=ticker,

                        mode=mode,

                        question=question,

                        status=result.status.value,

                        accepted_claims=len(
                            result.claims
                        ),

                        latency_ms=(
                            result.telemetry.total_latency_ms
                        ),
                    )
                )

                warnings.extend(
                    result.warnings
                )

                response.telemetry.cutoff_violations += (
                    result.telemetry.cutoff_violations
                )

                response.telemetry.scope_violations += (
                    result.telemetry.scope_violations
                )

                response.telemetry.citation_violations += (
                    result.telemetry.citation_violations
                )

                if (
                    result.status.value == "blocked"
                ):

                    response.status = "blocked"

                    response.warnings = list(
                        dict.fromkeys(warnings)
                    )

                    return finish()

                if (
                    result.status.value in {
                        "success",
                        "partial",
                    }
                    and result.claims
                    and result.telemetry.verification_performed
                ):

                    accepted.append(result)

                    if (
                        mode == "deep"
                        and modes[0] == "fast"
                    ):

                        telemetry.recovered_companies += 1

                    break

                if result.status.value != (
                    "insufficient_evidence"
                ):

                    break

        claims, sources = aggregate_sec_results(
            accepted
        )

        audit = validate_sec_evidence(

            sources=sources,

            claims=claims,

            tickers=tickers,

            as_of=request.as_of,

            start_date=request.start_date,
        )

        warnings.extend(audit["warnings"])

        response.warnings = list(
            dict.fromkeys(warnings)
        )

        response.telemetry.cutoff_violations += (
            audit["violations"]["cutoff"]
        )

        response.telemetry.scope_violations += (
            audit["violations"]["scope"]
        )

        response.telemetry.citation_violations += (
            audit["violations"]["citation"]
        )

        if not audit["valid"]:

            response.status = "blocked"

            response.answer = (
                "Aggregated evidence failed integrity checks."
            )

            return finish()

        response.telemetry.verification_performed = (
            bool(accepted)
        )

        if not claims:

            if statuses and all(
                status == "failed"
                for status in statuses
            ):

                response.status = "failed"

            response.answer = (
                "Insufficient accepted SEC evidence."
            )

            response.missing_companies = tickers

            return finish()

        response.claims = claims

        response.sources = sources

        response.covered_companies = sorted({
            source.ticker
            for source in sources
        })

        response.missing_companies = sorted(
            set(tickers)
            - set(response.covered_companies)
        )

        response.answer = "\n\n".join(

            f"{claim['claim']} "
            f"[{', '.join(claim['evidence_ids'])}]"

            for claim in claims
        )

        response.status = "partial"

        response.telemetry.verified_claims = len(
            claims
        )

        response.telemetry.total_sources = len(
            sources
        )

        response.adaptive_telemetry = telemetry

        return finish()
