from typing import TypedDict

from langchain_core.messages import BaseMessage

from agents.schemas import AgentResearchRequest

from agents.financial_schemas import (
    FinancialToolExecution,
)


class FinancialAgentState(TypedDict):

    request_id: str

    request: AgentResearchRequest

    messages: list[BaseMessage]

    pending_calls: list[dict]

    executions: list[FinancialToolExecution]

    seen_calls: list[str]

    model_calls: int

    tool_attempts: int

    inference_latency_ms: float

    warnings: list[str]

    stop_reason: str
