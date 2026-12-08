import time

from pydantic import (
    BaseModel,
    Field,
)

from agents.risk_context import (
    RiskResearchContext,
    PortfolioInputs,
)

from agents.risk_argument_resolver import (
    RiskArgumentResolver,
    ResolvedRiskRequest,
)

from agents.risk_schemas import (
    RiskAgentResponse,
)

from agents.nodes.risk_analyst import (
    RiskIntelligenceAgent,
)


class NaturalLanguageRiskResponse(BaseModel):

    status: str

    question: str

    resolution: ResolvedRiskRequest

    execution: RiskAgentResponse | None = None

    resolver_latency_ms: float = Field(
        default=0,
        ge=0,
    )

    total_latency_ms: float = Field(
        default=0,
        ge=0,
    )


class NaturalLanguageRiskAgent:

    def __init__(
        self,
        resolver=None,
        agent=None,
    ):

        self.resolver = (
            resolver
            if resolver is not None
            else RiskArgumentResolver()
        )

        self.agent = (
            agent
            if agent is not None
            else RiskIntelligenceAgent()
        )

    def research(
        self,
        question: str,
        context: RiskResearchContext,
        portfolio: PortfolioInputs | None = None,
    ):

        started = time.perf_counter()

        resolution = self.resolver.resolve(
            question,
            context,
            portfolio,
        )

        resolver_latency = (
            time.perf_counter() - started
        ) * 1000

        execution = None

        status = resolution.status

        if resolution.status == "resolved":

            execution = self.agent.research(
                resolution.request
            )

            status = execution.status.value

        return NaturalLanguageRiskResponse(
            status=status,
            question=question,
            resolution=resolution,
            execution=execution,
            resolver_latency_ms=resolver_latency,
            total_latency_ms=(
                time.perf_counter() - started
            ) * 1000,
        )
