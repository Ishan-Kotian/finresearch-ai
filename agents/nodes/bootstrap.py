from agents.schemas import (
    AgentEvent,
    AgentTask,
    AgentName,
)

from research.entities import extract_tickers


def validate_request(state):

    request = state["request"]

    tickers = (
        request.tickers
        or list(extract_tickers(request.question))
    )

    tickers = sorted(set(tickers))

    if not tickers:

        return {

            "status": "clarification_required",

            "events": [
                AgentEvent(
                    node="validate_request",
                    event="missing_company",
                )
            ],
        }

    return {

        "request": request.model_copy(
            update={"tickers": tickers}
        ),

        "status": "validated",

        "events": [
            AgentEvent(
                node="validate_request",
                event="validation_complete",
                details=", ".join(tickers),
            )
        ],
    }


def prepare_task(state):

    request = state["request"]

    task = AgentTask(

        agent=AgentName.FINANCIAL,

        objective=request.question,

        tickers=request.tickers,

        parameters={

            "as_of": request.as_of.isoformat(),

            "mode": request.mode,
        },
    )

    return {

        "tasks": [task],

        "status": "planned",

        "iterations": state["iterations"] + 1,

        "events": [
            AgentEvent(
                node="prepare_task",
                event="task_created",
                details=task.task_id,
            )
        ],
    }


def request_clarification(state):

    return {

        "status": "clarification_required",

        "answer": (
            "Please specify one or more supported "
            "companies: AAPL, AMD, GOOGL, MSFT, NVDA."
        ),

        "events": [
            AgentEvent(
                node="request_clarification",
                event="clarification_requested",
            )
        ],
    }


def route_request(state):

    if state["status"] == "validated":
        return "prepare_task"

    return "request_clarification"
