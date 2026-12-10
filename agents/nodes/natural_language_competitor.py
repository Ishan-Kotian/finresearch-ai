import time

from pydantic import (
    BaseModel,
    ConfigDict,
    FiniteFloat,
    Field,
    model_validator,
)

from agents.competitor_schemas import (
    CompetitorSecurityContext,
    CompetitorAgentResponse,
)

from agents.competitor_argument_resolver import (
    CompetitorArgumentResolver,
    ResolvedCompetitorRequest,
)

from agents.nodes.competitor_analyst import (
    CompetitorAnalystAgent,
)


class NaturalCompetitorResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    question: str

    status: str

    resolution: ResolvedCompetitorRequest

    execution: CompetitorAgentResponse | None = None

    resolver_latency_ms: FiniteFloat = Field(ge=0)

    total_latency_ms: FiniteFloat = Field(ge=0)

    @model_validator(mode="after")
    def validate_execution(self):

        if self.resolution.status != "resolved":

            if self.execution is not None:

                raise ValueError(
                    "Rejected resolution cannot execute"
                )

            if self.status != self.resolution.status:

                raise ValueError(
                    "Resolution status mismatch"
                )

        else:

            if self.execution is None:

                raise ValueError(
                    "Resolved request requires execution"
                )

            if (
                self.execution.request
                != self.resolution.request
            ):

                raise ValueError(
                    "Execution request mismatch"
                )

            if self.status != self.execution.status.value:

                raise ValueError(
                    "Execution status mismatch"
                )

        return self


class NaturalLanguageCompetitorAgent:

    def __init__(
        self,
        resolver=None,
        agent=None,
    ):

        self.resolver = (
            resolver
            if resolver is not None
            else CompetitorArgumentResolver()
        )

        self.agent = (
            agent
            if agent is not None
            else CompetitorAnalystAgent()
        )

    def research(
        self,
        question,
        context: CompetitorSecurityContext,
    ):

        started = time.perf_counter()

        resolution = self.resolver.resolve(
            question,
            context,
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

        return NaturalCompetitorResponse(
            question=question,
            status=status,
            resolution=resolution,
            execution=execution,
            resolver_latency_ms=resolver_latency,
            total_latency_ms=(
                time.perf_counter() - started
            ) * 1000,
        )
