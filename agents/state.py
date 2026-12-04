import operator

from typing import Annotated, TypedDict
from uuid import uuid4

from agents.schemas import (
    AgentResearchRequest,
    AgentTask,
    AgentResult,
    AgentToolCall,
    AgentEvent,
)


class ResearchAgentState(TypedDict):

    request_id: str

    request: AgentResearchRequest

    tasks: list[AgentTask]

    results: Annotated[
        list[AgentResult],
        operator.add,
    ]

    tool_calls: Annotated[
        list[AgentToolCall],
        operator.add,
    ]

    events: Annotated[
        list[AgentEvent],
        operator.add,
    ]

    warnings: Annotated[
        list[str],
        operator.add,
    ]

    iterations: int

    status: str

    answer: str


def create_initial_state(
    request: AgentResearchRequest,
) -> ResearchAgentState:

    return {

        "request_id": uuid4().hex,

        "request": request,

        "tasks": [],

        "results": [],

        "tool_calls": [],

        "events": [],

        "warnings": [],

        "iterations": 0,

        "status": "pending",

        "answer": "",
    }
