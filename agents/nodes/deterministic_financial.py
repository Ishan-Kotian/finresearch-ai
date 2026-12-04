import time

from uuid import uuid4

from agents.argument_resolver import (
    FinancialArgumentResolver,
)

from agents.financial_schemas import (
    FinancialAgentResponse,
    FinancialAgentTelemetry,
)

from agents.financial_evidence import (
    collect_sources,
    render_evidence_report,
)

from agents.tools.guard import (
    FinancialToolGuard,
)

from financial.tools.registry import (
    FinancialToolRegistry,
)

from agents.nodes.financial_analyst import (
    FinancialAnalystAgent,
)

from research.entities import extract_tickers


class DeterministicFinancialAgent:

    def __init__(
        self,
        registry=None,
        fallback=None,
        allow_fallback=False,
    ):

        self.registry = (
            registry
            if registry is not None
            else FinancialToolRegistry()
        )

        self.resolver = FinancialArgumentResolver(
            self.registry
        )

        self.guard = FinancialToolGuard(
            self.registry
        )

        self.fallback = fallback

        self.allow_fallback = allow_fallback

    def get_fallback(self):

        if self.fallback is None:

            self.fallback = FinancialAnalystAgent(
                registry=self.registry
            )

        return self.fallback

    def research(self, request):

        started = time.perf_counter()

        request_id = uuid4().hex

        explicit = set(request.tickers)

        inferred = set(
            extract_tickers(request.question)
        )

        if explicit and inferred - explicit:

            return FinancialAgentResponse(

                request_id=request_id,

                question=request.question,

                tickers=request.tickers,

                as_of=request.as_of.isoformat(),

                status="clarification_required",

                answer="Conflicting company scope.",

                warnings=[
                    "Question conflicts with trusted scope"
                ],

                telemetry=FinancialAgentTelemetry(),
            )

        tickers = sorted(explicit or inferred)

        request = request.model_copy(
            update={"tickers": tickers}
        )

        plan = self.resolver.resolve(request)

        if not plan.resolved:

            if self.allow_fallback and tickers:

                return self.get_fallback().research(
                    request
                )

            return FinancialAgentResponse(

                request_id=request_id,

                question=request.question,

                tickers=tickers,

                as_of=request.as_of.isoformat(),

                status="clarification_required",

                answer="Please clarify the financial request.",

                warnings=plan.warnings,

                telemetry=FinancialAgentTelemetry(

                    total_latency_ms=(
                        time.perf_counter() - started
                    ) * 1000,
                ),
            )

        call = {

            "id": uuid4().hex,

            "name": plan.tool_name,

            "args": plan.arguments,
        }

        try:

            execution = self.guard.execute(

                call,

                request,

                set(),
            )

        except Exception as exc:

            return FinancialAgentResponse(

                request_id=request_id,

                question=request.question,

                tickers=tickers,

                as_of=request.as_of.isoformat(),

                status="failed",

                answer="Financial execution failed.",

                warnings=[type(exc).__name__],

                telemetry=FinancialAgentTelemetry(

                    tool_attempts=1,

                    error_tools=1,

                    total_latency_ms=(
                        time.perf_counter() - started
                    ) * 1000,
                ),
            )

        successful = execution.status == "success"

        partial = execution.status == "partial"

        blocked = execution.status == "blocked"

        failed = execution.status == "error"

        if successful or partial:

            status = "partial"

            sources = collect_sources(
                execution.data
            )

        elif blocked:

            status = "blocked"

            sources = []

        elif failed:

            status = "failed"

            sources = []

        else:

            status = "unavailable"

            sources = []

        answer = render_evidence_report(
            [execution]
        )

        telemetry = FinancialAgentTelemetry(

            model_calls=0,

            tool_attempts=1,

            executed_tools=int(
                execution.executed
            ),

            successful_tools=int(successful),

            partial_tools=int(partial),

            blocked_tools=int(blocked),

            error_tools=int(failed),

            duplicate_calls=0,

            inference_latency_ms=0,

            tool_latency_ms=execution.latency_ms,

            total_latency_ms=(
                time.perf_counter() - started
            ) * 1000,
        )

        return FinancialAgentResponse(

            request_id=request_id,

            question=request.question,

            tickers=tickers,

            as_of=request.as_of.isoformat(),

            status=status,

            answer=answer,

            executions=[execution],

            sources=sources,

            warnings=execution.warnings,

            telemetry=telemetry,
        )
