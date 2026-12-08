import time

from pydantic import ValidationError

from risk.schemas import (
    RiskResearchRequest,
    RiskAssessmentResponse,
)

from risk.qualitative_schemas import (
    QualitativeRiskResponse,
)

from risk.taxonomy import (
    RiskStatus,
    RiskSeverity,
)

from risk.unified_settings import (
    DOMAIN_CATEGORIES,
    UNIFIED_LIMITATIONS,
)

from risk.unified_schemas import (
    UnifiedRiskResponse,
    RiskDomainExecution,
    expected_pairs,
    make_coverage,
)

from risk.unified_profiles import (
    build_company_profiles,
)

from risk.unified_evidence import (
    merge_records,
    select_referenced_evidence,
    UnifiedRiskIntegrityError,
)


class UnifiedRiskEngine:

    def __init__(
        self,
        financial_engine=None,
        market_engine=None,
        qualitative_engine=None,
    ):

        self.engines = {
            "financial": financial_engine,
            "market": market_engine,
            "qualitative": qualitative_engine,
        }

    def get_engine(self, domain):

        if self.engines[domain] is not None:
            return self.engines[domain]

        if domain == "financial":

            from risk.financial_engine import (
                FinancialRiskEngine,
            )

            engine = FinancialRiskEngine()

        elif domain == "market":

            from risk.market_engine import (
                MarketRiskEngine,
            )

            engine = MarketRiskEngine()

        elif domain == "qualitative":

            from risk.qualitative_engine import (
                QualitativeRiskEngine,
            )

            engine = QualitativeRiskEngine()

        else:

            raise ValueError("Unsupported domain")

        self.engines[domain] = engine

        return engine

    @staticmethod
    def build_domain_request(request, domain):

        if (
            domain == "qualitative"
            and not request.include_qualitative
        ):
            return None

        categories = [
            category
            for category in request.categories
            if category in DOMAIN_CATEGORIES[domain]
        ]

        if not categories:
            return None

        return RiskResearchRequest.model_validate({
            **request.model_dump(mode="python"),
            "categories": categories,
        })

    @staticmethod
    def validate_child(result, request, domain):

        schema = (
            QualitativeRiskResponse
            if domain == "qualitative"
            else RiskAssessmentResponse
        )

        # Reconstruct the model to catch mutations
        # made to nested lists or dictionaries.

        validated = schema.model_validate(
            result.model_dump(mode="python")
        )

        if validated.request != request:

            raise UnifiedRiskIntegrityError(
                f"{domain}: request mismatch"
            )

        if validated.status == RiskStatus.BLOCKED:

            raise UnifiedRiskIntegrityError(
                f"{domain}: blocked upstream response"
            )

        # The financial engine currently uses FAILED
        # for integrity and execution exceptions alike.

        if (
            domain == "financial"
            and validated.status == RiskStatus.FAILED
        ):

            raise UnifiedRiskIntegrityError(
                "Financial failure cannot be safely classified"
            )

        if validated.status == RiskStatus.FAILED:

            published = (
                validated.findings
                if domain == "qualitative"
                else validated.indicators
            )

            if published or validated.evidence:

                raise UnifiedRiskIntegrityError(
                    f"{domain}: failed response publishes data"
                )

        return validated

    def analyze(
        self,
        request,
        mode="fast",
        max_qualitative_tasks=5,
    ):

        if mode not in {"fast", "deep"}:
            raise ValueError("Invalid research mode")

        if (
            type(max_qualitative_tasks) is not int
            or not 1 <= max_qualitative_tasks <= 25
        ):
            raise ValueError("Invalid qualitative budget")

        request = RiskResearchRequest.model_validate(
            request.model_dump(mode="python")
        )

        started = time.perf_counter()

        indicators = {}

        findings = {}

        evidence = {}

        executions = []

        warnings = []

        limitations = list(UNIFIED_LIMITATIONS)

        blocked = False

        for domain in DOMAIN_CATEGORIES:

            child_request = self.build_domain_request(
                request,
                domain,
            )

            if child_request is None:
                continue

            domain_started = time.perf_counter()

            try:

                engine = self.get_engine(domain)

                if domain == "qualitative":

                    raw = engine.analyze(
                        child_request.model_copy(deep=True),
                        mode=mode,
                        max_tasks=max_qualitative_tasks,
                    )

                else:

                    raw = engine.analyze(
                        child_request.model_copy(deep=True)
                    )

                result = self.validate_child(
                    raw,
                    child_request,
                    domain,
                )

                domain_indicators = (
                    []
                    if domain == "qualitative"
                    else result.indicators
                )

                domain_findings = (
                    result.findings
                    if domain == "qualitative"
                    else []
                )

                merge_records(
                    indicators,
                    domain_indicators,
                    "indicator_id",
                )

                merge_records(
                    findings,
                    domain_findings,
                    "finding_id",
                )

                merge_records(
                    evidence,
                    result.evidence,
                    "evidence_id",
                )

                executions.append(
                    RiskDomainExecution(
                        domain=domain,
                        status=result.status,
                        indicator_count=len(
                            domain_indicators
                        ),
                        finding_count=len(
                            domain_findings
                        ),
                        evidence_count=len(
                            result.evidence
                        ),
                        latency_ms=(
                            time.perf_counter()
                            - domain_started
                        ) * 1000,
                        warnings=result.warnings,
                    )
                )

                warnings.extend(
                    f"{domain}: {message}"
                    for message in result.warnings
                )

                limitations.extend(
                    result.limitations
                )

            except (
                UnifiedRiskIntegrityError,
                ValidationError,
            ) as error:

                blocked = True

                warnings.append(
                    f"{domain}: integrity validation failed"
                )

                executions.append(
                    RiskDomainExecution(
                        domain=domain,
                        status=RiskStatus.BLOCKED,
                        latency_ms=(
                            time.perf_counter()
                            - domain_started
                        ) * 1000,
                        warnings=[
                            type(error).__name__
                        ],
                    )
                )

                break

            except Exception as error:

                # Financial exceptions remain ambiguous
                # until typed upstream errors are added.

                domain_status = (
                    RiskStatus.BLOCKED
                    if domain == "financial"
                    else RiskStatus.FAILED
                )

                executions.append(
                    RiskDomainExecution(
                        domain=domain,
                        status=domain_status,
                        latency_ms=(
                            time.perf_counter()
                            - domain_started
                        ) * 1000,
                        warnings=[
                            type(error).__name__
                        ],
                    )
                )

                warnings.append(
                    f"{domain}: execution failed"
                )

                if domain_status == RiskStatus.BLOCKED:

                    blocked = True

                    break

        if blocked:

            indicators.clear()
            findings.clear()
            evidence.clear()

        indicator_list = list(indicators.values())

        finding_list = list(findings.values())

        try:

            evidence_list = select_referenced_evidence(
                evidence,
                indicator_list,
                finding_list,
            )

        except UnifiedRiskIntegrityError:

            blocked = True

            indicator_list = []
            finding_list = []
            evidence_list = []

            warnings.append(
                "Unified evidence reference validation failed"
            )

        quantitative_expected = expected_pairs(
            request,
            ["financial", "market"],
        )

        qualitative_expected = expected_pairs(
            request,
            ["qualitative"],
        )

        quantitative_covered = {
            (item.ticker, item.category)
            for item in indicator_list
            if item.severity != RiskSeverity.UNASSESSED
        }

        qualitative_covered = {
            (item.ticker, item.category)
            for item in finding_list
        }

        has_assessed = bool(
            quantitative_covered
            or qualitative_covered
        )

        if blocked:

            status = RiskStatus.BLOCKED

        elif not has_assessed:

            if any(
                item.status == RiskStatus.FAILED
                for item in executions
            ):

                status = RiskStatus.FAILED

                indicator_list = []
                finding_list = []
                evidence_list = []

            else:

                status = RiskStatus.UNAVAILABLE

        elif (
            quantitative_covered == quantitative_expected
            and qualitative_covered == qualitative_expected
            and executions
            and all(
                item.status == RiskStatus.SUCCESS
                for item in executions
            )
        ):

            status = RiskStatus.SUCCESS

        else:

            status = RiskStatus.PARTIAL

        def build_response():

            return UnifiedRiskResponse(
                request=request,
                status=status,
                indicators=indicator_list,
                findings=finding_list,
                evidence=evidence_list,
                executions=executions,
                companies=build_company_profiles(
                    request,
                    indicator_list,
                    finding_list,
                ),
                quantitative_coverage=make_coverage(
                    len(quantitative_expected),
                    len(quantitative_covered),
                ),
                qualitative_coverage=make_coverage(
                    len(qualitative_expected),
                    len(qualitative_covered),
                ),
                warnings=list(dict.fromkeys(warnings)),
                limitations=list(dict.fromkeys(limitations)),
                latency_ms=(
                    time.perf_counter() - started
                ) * 1000,
            )

        try:

            return build_response()

        except ValidationError:

            # Final publication boundary.

            status = RiskStatus.BLOCKED

            indicator_list = []
            finding_list = []
            evidence_list = []

            quantitative_covered = set()
            qualitative_covered = set()

            warnings.append(
                "Final unified response validation failed"
            )

            return build_response()
