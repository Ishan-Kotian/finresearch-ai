from typing import TypedDict, Any

from agents.competitor_schemas import (
    CompetitorAgentRequest,
    CompetitorAgentStatus,
    CompetitorAgentResponse,
)


class CompetitorAgentState(TypedDict, total=False):

    request_id: str

    request: CompetitorAgentRequest

    started_at: float

    status: CompetitorAgentStatus

    selected_domains: list[str]

    raw_result: Any

    validated_result: Any

    engine_calls: int

    engine_latency_ms: float

    payload_bytes: int

    validation_performed: bool

    executed_nodes: list[str]

    warnings: list[str]

    response: CompetitorAgentResponse
