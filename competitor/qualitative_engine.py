import logging
import time

from uuid import uuid4

from agents.nodes.sec_research import (
    SECResearchAgent,
)

from agents.sec_schemas import (
    SECResearchRequest,
    SECResearchResponse,
)

from competitor.taxonomy import CompetitorStatus

from competitor.qualitative_taxonomy import (
    QualitativeTaskStatus,
)

from competitor.qualitative_schemas import (
    QualitativePeerRequest,
    QualitativePeerResponse,
    CompetitiveTaskResult,
)

from competitor.qualitative_planner import (
    build_research_plan,
)

from competitor.qualitative_evidence import (
    extract_verified_findings,
)


logger = logging.getLogger(__name__)


class QualitativeCompetitorEngine:

    def __init__(self, agent=None):

        self.agent = (

            agent

            if agent is not None

            else SECResearchAgent()
        )

    def execute_task(self, task, request):

        started = time.perf_counter()

        warnings = []

        findings = []

        evidence = []

        status = QualitativeTaskStatus.FAILED

        try:

            sec_request = SECResearchRequest(

                question=task.question,

                tickers=[task.ticker],

                as_of=request.as_of,

                start_date=request.start_date,

                mode=request.mode,

                top_k=request.top_k,
            )

            raw_response = self.agent.research(
                sec_request
            )

            response = SECResearchResponse.model_validate(
                dict(raw_response)
            )

            warnings.extend(response.warnings)

            if response.status.value in {
                "success",
                "partial",
            }:

                try:

                    findings, evidence = (
                        extract_verified_findings(
                            task,
                            request,
                            response,
                        )
                    )

                    status = (

                        QualitativeTaskStatus.EVIDENCE_AVAILABLE

                        if findings

                        else QualitativeTaskStatus.INSUFFICIENT_EVIDENCE
                    )

                except (ValueError, KeyError, TypeError):

                    findings = []

                    evidence = []

                    status = QualitativeTaskStatus.BLOCKED

                    warnings.append(
                        "Competitive evidence integrity check failed"
                    )

            elif response.status.value in {
                "blocked",
                "clarification_required",
            }:

                status = QualitativeTaskStatus.BLOCKED

            elif response.status.value == "insufficient_evidence":

                status = (
                    QualitativeTaskStatus.INSUFFICIENT_EVIDENCE
                )

            else:

                status = QualitativeTaskStatus.FAILED

        except Exception as error:

            logger.exception(
                "Competitive research task failed"
            )

            findings = []

            evidence = []

            status = QualitativeTaskStatus.FAILED

            warnings.append(
                f"Research task failed: {type(error).__name__}"
            )

        task_result = CompetitiveTaskResult(

            task=task,

            status=status,

            finding_ids=[
                finding.finding_id
                for finding in findings
            ],

            warnings=warnings,

            latency_ms=(
                time.perf_counter() - started
            ) * 1000,
        )

        return task_result, findings, evidence

    def analyze(self, request):

        started = time.perf_counter()

        request = QualitativePeerRequest.model_validate(
            request.model_dump(mode="python")
        )

        request_id = uuid4().hex

        plan = build_research_plan(request)

        task_results = []

        findings = []

        evidence_map = {}

        warnings = []

        for index, task in enumerate(plan):

            if index >= request.max_tasks:

                task_results.append(

                    CompetitiveTaskResult(

                        task=task,

                        status=(
                            QualitativeTaskStatus.NOT_EXECUTED
                        ),

                        warnings=[
                            "Research task budget exhausted"
                        ],
                    )
                )

                continue

            result, new_findings, new_evidence = (
                self.execute_task(
                    task,
                    request,
                )
            )

            task_results.append(result)

            findings.extend(new_findings)

            for source in new_evidence:

                evidence_map[
                    source.evidence_id
                ] = source

        executed = sum(

            item.status
            != QualitativeTaskStatus.NOT_EXECUTED

            for item in task_results
        )

        covered = sum(

            item.status
            == QualitativeTaskStatus.EVIDENCE_AVAILABLE

            for item in task_results
        )

        if executed < len(plan):

            warnings.append(
                "Some research dimensions were not executed"
            )

        if covered:

            status = CompetitorStatus.PARTIAL

        elif any(

            item.status == QualitativeTaskStatus.BLOCKED

            for item in task_results
        ):

            status = CompetitorStatus.BLOCKED

        elif any(

            item.status == QualitativeTaskStatus.FAILED

            for item in task_results
        ):

            status = CompetitorStatus.FAILED

        else:

            status = CompetitorStatus.UNAVAILABLE

        if covered < len(plan):

            warnings.append(
                "Incomplete qualitative evidence coverage"
            )

        return QualitativePeerResponse(

            request_id=request_id,

            request=request,

            status=status,

            tasks=task_results,

            findings=findings,

            evidence=list(evidence_map.values()),

            requested_tasks=len(plan),

            executed_tasks=executed,

            covered_tasks=covered,

            evidence_coverage=covered / len(plan),

            warnings=warnings,

            latency_ms=(
                time.perf_counter() - started
            ) * 1000,
        )
