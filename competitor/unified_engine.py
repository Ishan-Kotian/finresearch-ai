import logging
import time

from collections import Counter
from uuid import uuid4

from competitor.taxonomy import CompetitorStatus

from competitor.unified_schemas import (
    ResearchDomain,
    UnifiedCompetitorRequest,
    UnifiedCompetitorResponse,
    UnifiedCoverage,
    DomainResult,
)

from competitor.unified_guard import (
    validate_domain_output,
)


logger = logging.getLogger(__name__)


def financial_factory():

    from competitor.financial_engine import FinancialPeerEngine

    return FinancialPeerEngine()


def market_factory():

    from competitor.market_engine import MarketPeerEngine

    return MarketPeerEngine()


def qualitative_factory():

    from competitor.qualitative_engine import (
        QualitativeCompetitorEngine,
    )

    return QualitativeCompetitorEngine()


def segment_factory():

    from segments.engine import SegmentIntelligenceEngine

    return SegmentIntelligenceEngine()


class UnifiedCompetitorEngine:

    def __init__(
        self,
        factories=None,
        taxonomy_registry=None,
    ):

        self.taxonomy_registry = taxonomy_registry

        self.factories = {

            ResearchDomain.FINANCIAL: financial_factory,

            ResearchDomain.MARKET: market_factory,

            ResearchDomain.QUALITATIVE: qualitative_factory,

            ResearchDomain.SEGMENT: segment_factory,

            ResearchDomain.HISTORICAL_SEGMENT:
                self.historical_factory,
        }

        if factories is not None:

            self.factories.update(factories)

        self.engines = {}

    def historical_factory(self):

        from segments.store import SegmentFactStore

        from segments.historical_engine import (
            HistoricalSegmentEngine,
        )

        if self.taxonomy_registry is None:

            raise ValueError(
                "Reviewed taxonomy registry required"
            )

        return HistoricalSegmentEngine(
            store=SegmentFactStore.from_parquet(),
            registry=self.taxonomy_registry,
        )

    def get_engine(self, domain):

        if domain not in self.engines:

            self.engines[domain] = self.factories[domain]()

        return self.engines[domain]

    def execute_domain(self, domain, request):

        started = time.perf_counter()

        def result(status, data=None, warnings=None):

            return DomainResult(
                domain=domain,
                status=status,
                data=data,
                warnings=warnings or [],
                latency_ms=(
                    time.perf_counter() - started
                ) * 1000,
            )

        try:

            engine = self.get_engine(domain)

            raw = engine.analyze(request)

        except FileNotFoundError:

            return result(
                CompetitorStatus.UNAVAILABLE,
                warnings=["Required local dataset unavailable"],
            )

        except Exception as error:

            logger.exception(
                "Competitor domain execution failed: %s",
                domain.value,
            )

            return result(
                CompetitorStatus.FAILED,
                warnings=[
                    "Domain execution failed: "
                    + type(error).__name__
                ],
            )

        try:

            status, data, warnings = validate_domain_output(
                domain,
                raw,
                request,
            )

            return result(status, data, warnings)

        except Exception as error:

            logger.exception(
                "Competitor publication blocked: %s",
                domain.value,
            )

            return result(
                CompetitorStatus.BLOCKED,
                warnings=[
                    "Publication validation failed: "
                    + type(error).__name__
                ],
            )

    def analyze(self, request):

        started = time.perf_counter()

        request = UnifiedCompetitorRequest.model_validate(
            request.model_dump(mode="python")
        )

        results = []

        for domain in request.requested_domains:

            domain_request = getattr(
                request,
                domain.value,
            )

            results.append(
                self.execute_domain(
                    domain,
                    domain_request,
                )
            )

        counts = Counter(
            item.status for item in results
        )

        total = len(results)

        successful = counts[CompetitorStatus.SUCCESS]

        partial = counts[CompetitorStatus.PARTIAL]

        if successful == total:

            status = CompetitorStatus.SUCCESS

        elif successful or partial:

            status = CompetitorStatus.PARTIAL

        elif counts[CompetitorStatus.BLOCKED]:

            status = CompetitorStatus.BLOCKED

        elif counts[CompetitorStatus.FAILED]:

            status = CompetitorStatus.FAILED

        else:

            status = CompetitorStatus.UNAVAILABLE

        coverage = UnifiedCoverage(
            requested_domains=total,
            successful_domains=successful,
            partial_domains=partial,
            unavailable_domains=counts[
                CompetitorStatus.UNAVAILABLE
            ],
            blocked_domains=counts[
                CompetitorStatus.BLOCKED
            ],
            failed_domains=counts[
                CompetitorStatus.FAILED
            ],
            coverage_ratio=(successful + partial) / total,
        )

        warnings = [

            f"{item.domain.value}: {warning}"

            for item in results

            for warning in item.warnings
        ]

        return UnifiedCompetitorResponse(
            request_id=str(uuid4()),
            request=request,
            status=status,
            results=results,
            coverage=coverage,
            warnings=warnings,
            limitations=[
                "Domain coverage is not factual accuracy.",
                "Partial domains may have incomplete evidence.",
                "Peer selection is caller-specified.",
                "No overall competitive superiority score.",
                "Evidence identifiers are domain-scoped.",
                "Execution is sequential.",
                "No hard execution timeout is enforced.",
            ],
            total_latency_ms=(
                time.perf_counter() - started
            ) * 1000,
            orchestration_llm_calls=0,
        )
