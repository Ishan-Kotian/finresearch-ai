import time

from uuid import uuid4

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from research.entities import extract_tickers

from research.schemas import ResearchRequest

from research.verified_rag_engine import (
    VerifiedFinancialRAGEngine,
)

from agents.sec_state import SECResearchState

from agents.sec_schemas import (
    SECResearchResponse,
    SECResearchStatus,
    SECResearchSource,
    SECResearchTelemetry,
)

from agents.tools.sec_guard import (
    validate_sec_evidence,
    to_dictionary,
)


class SECResearchAgent:

    def __init__(self, engine=None):

        self.engine = engine

        self.graph = self.build_graph()

    def get_engine(self):

        if self.engine is None:

            self.engine = VerifiedFinancialRAGEngine()

        return self.engine

    def build_graph(self):

        builder = StateGraph(SECResearchState)

        builder.add_node(
            "validate_request",
            self.validate_request,
        )

        builder.add_node(
            "research_filings",
            self.research_filings,
        )

        builder.add_node(
            "validate_evidence",
            self.validate_evidence,
        )

        builder.add_node(
            "finalize",
            self.finalize,
        )

        builder.add_edge(
            START,
            "validate_request",
        )

        builder.add_conditional_edges(

            "validate_request",

            self.route_validation,

            {
                "research": "research_filings",
                "finalize": "finalize",
            },
        )

        builder.add_conditional_edges(

            "research_filings",

            self.route_research,

            {
                "validate": "validate_evidence",
                "finalize": "finalize",
            },
        )

        builder.add_edge(
            "validate_evidence",
            "finalize",
        )

        builder.add_edge(
            "finalize",
            END,
        )

        return builder.compile()

    @staticmethod
    def validate_request(state):

        request = state["request"]

        inferred = set(
            extract_tickers(request.question)
        )

        explicit = set(request.tickers)

        if explicit and inferred - explicit:

            return {

                "status": "clarification_required",

                "warnings": [
                    "Question conflicts with company scope"
                ],
            }

        tickers = sorted(explicit or inferred)

        if not tickers:

            return {

                "status": "clarification_required",

                "warnings": [
                    "Please specify a supported company"
                ],
            }

        if (
            request.start_date
            and request.start_date > request.as_of
        ):

            return {

                "status": "blocked",

                "warnings": [
                    "Invalid research date range"
                ],
            }

        return {

            "tickers": tickers,

            "status": "validated",
        }

    @staticmethod
    def route_validation(state):

        if state["status"] == "validated":

            return "research"

        return "finalize"

    def research_filings(self, state):

        request = state["request"]

        try:

            rag_request = ResearchRequest(

                question=request.question,

                tickers=state["tickers"],

                mode=request.mode,

                top_k=request.top_k,

                start_date=request.start_date,

                end_date=request.as_of,
            )

            result = self.get_engine().research(
                rag_request
            )

            return {

                "raw_result": result,

                "status": "retrieved",
            }

        except Exception as exc:

            return {

                "status": "failed",

                "warnings": state["warnings"] + [

                    f"SEC research failed: {type(exc).__name__}"
                ],
            }

    @staticmethod
    def route_research(state):

        if state["status"] == "retrieved":

            return "validate"

        return "finalize"

    @staticmethod
    def validate_evidence(state):

        result = to_dictionary(
            state["raw_result"]
        )

        request = state["request"]

        sources = result.get("sources", [])

        claims = result.get("claims", [])

        audit = validate_sec_evidence(

            sources=sources,

            claims=claims,

            tickers=state["tickers"],

            as_of=request.as_of,

            start_date=request.start_date,
        )

        warnings = (

            state["warnings"]

            + result.get("limitations", [])

            + audit["warnings"]
        )

        telemetry = SECResearchTelemetry(

            cutoff_violations=(
                audit["violations"]["cutoff"]
            ),

            scope_violations=(
                audit["violations"]["scope"]
            ),

            citation_violations=(
                audit["violations"]["citation"]
            ),

            verification_performed=result.get(
                "verification_performed",
                False,
            ),

            rag_telemetry=(
                result.get("rag_telemetry") or {}
            ),

            verification_telemetry=(
                result.get("verification_telemetry") or {}
            ),
        )

        response = SECResearchResponse(

            request_id=state["request_id"],

            question=request.question,

            tickers=state["tickers"],

            as_of=request.as_of,

            status=SECResearchStatus.BLOCKED,

            warnings=warnings,

            telemetry=telemetry,
        )

        if not audit["valid"]:

            response.answer = (
                "Research withheld because evidence "
                "integrity validation failed."
            )

            return {

                "response": response,

                "status": "blocked",
            }

        if not telemetry.verification_performed:

            response.answer = (
                "No verified research claims are available."
            )

            response.status = (
                SECResearchStatus.INSUFFICIENT_EVIDENCE
            )

            return {

                "response": response,

                "status": response.status.value,
            }

        if not claims:

            response.answer = (
                "Insufficient verified evidence to "
                "answer the research question."
            )

            response.status = (
                SECResearchStatus.INSUFFICIENT_EVIDENCE
            )

            return {

                "response": response,

                "status": response.status.value,
            }

        if result.get("status") not in {
            "success",
            "partial",
        }:

            response.status = SECResearchStatus.FAILED

            response.answer = (
                "The underlying verification engine "
                "did not return an accepted result."
            )

            return {

                "response": response,

                "status": response.status.value,
            }

        cited_ids = {

            evidence_id

            for claim in claims

            for evidence_id in claim.get(
                "evidence_ids",
                [],
            )
        }

        selected_sources = [

            SECResearchSource.model_validate(source)

            for source in sources

            if source["evidence_id"] in cited_ids
        ]

        covered = sorted({

            source.ticker

            for source in selected_sources
        })

        missing = sorted(

            set(state["tickers"]) - set(covered)
        )

        lines = []

        for claim in claims:

            text = claim.get("claim", "").strip()

            if not text:

                continue

            citations = ", ".join(
                claim["evidence_ids"]
            )

            lines.append(
                f"{text} [{citations}]"
            )

        if not lines:

            response.status = (
                SECResearchStatus.INSUFFICIENT_EVIDENCE
            )

            response.answer = "No usable verified claims."

            return {

                "response": response,

                "status": response.status.value,
            }

        response.answer = "\n\n".join(lines)

        response.claims = claims

        response.sources = selected_sources

        response.covered_companies = covered

        response.missing_companies = missing

        response.telemetry.total_sources = len(
            selected_sources
        )

        response.telemetry.verified_claims = len(
            lines
        )

        # Citation coverage is not full question coverage.

        response.status = SECResearchStatus.PARTIAL

        if missing:

            response.warnings.append(

                "Missing company evidence: "

                + ", ".join(missing)
            )

        return {

            "response": response,

            "status": response.status.value,
        }

    @staticmethod
    def finalize(state):

        if state["response"] is not None:

            return {}

        request = state["request"]

        status = state["status"]

        if status not in {

            "blocked",

            "clarification_required",

            "failed",
        }:

            status = "failed"

        response = SECResearchResponse(

            request_id=state["request_id"],

            question=request.question,

            tickers=state["tickers"],

            as_of=request.as_of,

            status=SECResearchStatus(status),

            answer=" ".join(state["warnings"]),

            warnings=state["warnings"],
        )

        return {"response": response}

    def research(self, request):

        started = time.perf_counter()

        request_id = uuid4().hex

        try:

            result = self.graph.invoke({

                "request_id": request_id,

                "request": request,

                "tickers": request.tickers,

                "status": "pending",

                "raw_result": None,

                "response": None,

                "warnings": [],

            }, config={"recursion_limit": 10})

            response = result["response"]

        except Exception as exc:

            response = SECResearchResponse(

                request_id=request_id,

                question=request.question,

                tickers=request.tickers,

                as_of=request.as_of,

                status=SECResearchStatus.FAILED,

                answer="SEC research workflow failed.",

                warnings=[type(exc).__name__],
            )

        response.telemetry.total_latency_ms = (

            time.perf_counter() - started

        ) * 1000

        return response
