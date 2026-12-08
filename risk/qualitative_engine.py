import time

from agents.nodes.adaptive_sec import (
    AdaptiveSECResearchAgent,
)

from agents.sec_schemas import (
    SECResearchRequest,
)

from risk.schemas import RiskCoverage

from risk.taxonomy import RiskStatus

from risk.qualitative_planner import (
    QualitativeRiskPlanner,
)

from risk.qualitative_schemas import (
    QualitativeRiskFinding,
    QualitativeTaskResult,
    QualitativeRiskResponse,
)

from risk.qualitative_evidence import (
    stable_hash,
    validate_task_result,
    convert_sec_evidence,
    QualitativeIntegrityError,
)

from risk.qualitative_settings import (
    DEFAULT_QUALITATIVE_TASKS,
    MAX_QUALITATIVE_TASKS,
    MAX_CLAIMS_PER_TASK,
    MAX_SOURCES_PER_CLAIM,
    QUALITATIVE_TOP_K,
)


class QualitativeRiskEngine:

    def __init__(self, agent=None, planner=None):

        self.agent = (
            agent if agent is not None
            else AdaptiveSECResearchAgent()
        )

        self.planner = (
            planner if planner is not None
            else QualitativeRiskPlanner()
        )

    def execute_task(self, task, mode):

        started = time.perf_counter()

        request = SECResearchRequest(
            question=task.question,
            tickers=[task.ticker],
            start_date=task.start_date,
            as_of=task.end_date,
            mode=mode,
            top_k=QUALITATIVE_TOP_K,
        )

        result = self.agent.research(request)

        status = result.status.value

        if status == "blocked":

            raise QualitativeIntegrityError(
                "Upstream SEC research blocked"
            )

        validate_task_result(
            result,
            task,
        )

        findings = []

        evidence = {}

        warnings = list(result.warnings)

        if status in {"success", "partial"}:

            sources = {
                item.evidence_id: item
                for item in result.sources
            }

            seen_claims = set()

            for claim in result.claims:

                if len(findings) >= MAX_CLAIMS_PER_TASK:

                    warnings.append(
                        "Finding publication limit reached"
                    )

                    break

                text = claim["claim"].strip()

                if not text or len(text) > 2000:
                    continue

                normalized = " ".join(
                    text.lower().split()
                )

                if normalized in seen_claims:
                    continue

                source_ids = list(
                    dict.fromkeys(
                        claim["evidence_ids"]
                    )
                )

                if (
                    not source_ids
                    or len(source_ids) > MAX_SOURCES_PER_CLAIM
                ):

                    warnings.append(
                        "Claim withheld: invalid citation count"
                    )

                    continue

                new_ids = []

                for key in source_ids:

                    if key not in sources:

                        raise QualitativeIntegrityError(
                            "Missing SEC citation"
                        )

                    item = convert_sec_evidence(
                        sources[key]
                    )

                    evidence[item.evidence_id] = item

                    new_ids.append(
                        item.evidence_id
                    )

                new_ids = list(
                    dict.fromkeys(new_ids)
                )

                finding_id = (
                    "QR-" + stable_hash({
                        "task": task.task_id,
                        "claim": text,
                        "evidence": sorted(new_ids),
                    })[:32]
                )

                findings.append(
                    QualitativeRiskFinding(
                        finding_id=finding_id,
                        ticker=task.ticker,
                        category=task.category,
                        claim=text,
                        evidence_ids=new_ids,
                    )
                )

                seen_claims.add(normalized)

        task_result = QualitativeTaskResult(
            task_id=task.task_id,
            ticker=task.ticker,
            category=task.category,
            status=(
                "accepted"
                if findings
                else status
            ),
            finding_count=len(findings),
            latency_ms=(
                time.perf_counter() - started
            ) * 1000,
        )

        return (
            findings,
            list(evidence.values()),
            task_result,
            warnings,
        )

    def analyze(
        self,
        request,
        mode="fast",
        max_tasks=DEFAULT_QUALITATIVE_TASKS,
    ):

        started = time.perf_counter()

        if mode not in {"fast", "deep"}:

            raise ValueError("Unsupported research mode")

        if (
            type(max_tasks) is not int
            or not 1 <= max_tasks <= MAX_QUALITATIVE_TASKS
        ):

            raise ValueError("Invalid task budget")

        planned = self.planner.plan(request)

        findings = []

        evidence = {}

        task_results = []

        warnings = []

        status = RiskStatus.UNAVAILABLE

        covered = set()

        try:

            for task in planned[:max_tasks]:

                items, sources, execution, messages = (
                    self.execute_task(task, mode)
                )

                findings.extend(items)

                task_results.append(execution)

                warnings.extend(
                    f"{task.task_id}: {message}"
                    for message in messages
                )

                for source in sources:

                    evidence[source.evidence_id] = source

            if len(planned) > max_tasks:

                warnings.append(
                    f"Task budget reached: "
                    f"{len(planned) - max_tasks} "
                    f"planned tasks were not executed"
                )

            covered = {
                (item.ticker, item.category)
                for item in findings
            }

            if findings:

                # Evidence coverage does not prove that
                # every material risk has been identified.

                status = RiskStatus.PARTIAL

            elif task_results and all(
                item.status == "failed"
                for item in task_results
            ):

                status = RiskStatus.FAILED

        except QualitativeIntegrityError as error:

            findings = []

            evidence = {}

            covered = set()

            task_results = []

            status = RiskStatus.BLOCKED

            warnings.append(str(error))

        except Exception as error:

            findings = []

            evidence = {}

            covered = set()

            task_results = []

            status = RiskStatus.FAILED

            warnings.append(
                "Qualitative execution failed: "
                + type(error).__name__
            )

        requested = len(planned)

        assessed = len(covered)

        return QualitativeRiskResponse(
            request=request,
            status=status,
            findings=findings,
            evidence=list(evidence.values()),
            tasks=task_results,
            disclosure_coverage=RiskCoverage(
                requested=requested,
                assessed=assessed,
                unassessed=requested - assessed,
                coverage_ratio=(
                    assessed / requested
                    if requested else 0.0
                ),
            ),
            warnings=list(dict.fromkeys(warnings)),
            latency_ms=(
                time.perf_counter() - started
            ) * 1000,
        )
