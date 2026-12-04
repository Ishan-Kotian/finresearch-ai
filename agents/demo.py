import json

from agents.schemas import (
    AgentResearchRequest,
)

from agents.state import (
    create_initial_state,
)

from agents.graphs.bootstrap import (
    build_bootstrap_graph,
)


def main():

    graph = build_bootstrap_graph()

    request = AgentResearchRequest(

        question=(
            "Compare NVIDIA and Microsoft "
            "FY2025 revenue"
        ),

        tickers=["NVDA", "MSFT"],

        as_of="2026-11-04",
    )

    state = create_initial_state(
        request
    )

    result = graph.invoke(

        state,

        config={
            "recursion_limit": 12
        },
    )

    print("\nFINRESEARCH AI — AGENT WORKFLOW")

    print("Request ID:", result["request_id"])

    print("Status:", result["status"])

    print("Iterations:", result["iterations"])

    print("\nAGENT TASKS")

    for task in result["tasks"]:

        print(json.dumps(
            task.model_dump(mode="json"),
            indent=2,
        ))

    print("\nWORKFLOW EVENTS")

    for event in result["events"]:

        print(
            event.node,
            "->",
            event.event,
        )

    print("\nGRAPH DEFINITION")

    print(
        graph.get_graph().draw_mermaid()
    )


if __name__ == "__main__":

    main()
