from typing import TypedDict

from agents.market_schemas import (
    MarketResearchRequest,
    MarketResearchResponse,
)

from agents.market_argument_resolver import (
    ResolvedMarketCall,
)

from agents.market_security_schemas import (
    MarketSecurityContext,
    MarketSecuritySession,
    GuardedMarketResult,
)


class MarketAgentState(TypedDict, total=False):

    request_id: str

    request: MarketResearchRequest

    context: MarketSecurityContext

    session: MarketSecuritySession

    resolved: ResolvedMarketCall

    execution: GuardedMarketResult

    response: MarketResearchResponse

    started_at: float

    resolver_latency_ms: float

    status: str

    warnings: list[str]
