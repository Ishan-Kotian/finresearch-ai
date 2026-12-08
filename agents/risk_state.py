from typing import Any, TypedDict

from agents.risk_schemas import (
    RiskAgentRequest,
    RiskAgentResponse,
)


class RiskAgentState(TypedDict, total=False):

    request_id: str

    request: RiskAgentRequest

    selected_engine: str

    raw_result: Any

    data: dict

    status: str

    warnings: list[str]

    limitations: list[str]

    engine_calls: int

    started_at: float

    engine_latency_ms: float

    payload_bytes: int

    validation_performed: bool

    response: RiskAgentResponse
