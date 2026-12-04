from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from agents.state import ResearchAgentState

from agents.nodes.bootstrap import (
    validate_request,
    prepare_task,
    request_clarification,
    route_request,
)


def build_bootstrap_graph():

    builder = StateGraph(
        ResearchAgentState
    )

    builder.add_node(
        "validate_request",
        validate_request,
    )

    builder.add_node(
        "prepare_task",
        prepare_task,
    )

    builder.add_node(
        "request_clarification",
        request_clarification,
    )

    builder.add_edge(
        START,
        "validate_request",
    )

    builder.add_conditional_edges(

        "validate_request",

        route_request,

        {
            "prepare_task": "prepare_task",

            "request_clarification":
                "request_clarification",
        },
    )

    builder.add_edge(
        "prepare_task",
        END,
    )

    builder.add_edge(
        "request_clarification",
        END,
    )

    return builder.compile()
