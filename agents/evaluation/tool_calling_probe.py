import json
import time

from agents.llm import create_agent_llm

from agents.tools.financial import (
    build_financial_tools,
)


def main():

    tools = build_financial_tools()

    selected = [

        tool

        for tool in tools

        if tool.name == "get_financial_metric"
    ]

    llm = create_agent_llm()

    model = llm.bind_tools(selected)

    started = time.perf_counter()

    response = model.invoke([

        (
            "system",

            "You are a financial research agent. "
            "Use the provided tool to retrieve facts. "
            "Do not invent financial values."
        ),

        (
            "human",

            "Retrieve NVIDIA revenue for the period "
            "2024-01-29 through 2025-01-26, "
            "using an information cutoff of 2026-11-04."
        ),
    ])

    print("\nFINRESEARCH AI — TOOL CALLING PROBE")

    print(json.dumps({

        "content": response.content,

        "tool_calls": response.tool_calls,

        "invalid_tool_calls": (
            response.invalid_tool_calls
        ),

        "elapsed_seconds": round(
            time.perf_counter() - started,
            4,
        ),

    }, indent=2, default=str))

    valid_calls = [

        call

        for call in response.tool_calls

        if call["name"] == "get_financial_metric"
    ]

    if len(valid_calls) != 1:

        print("\nPROBE FAILED: expected one tool call")

        return

    call = valid_calls[0]

    expected = {

        "ticker": "NVDA",

        "metric": "revenue",

        "start_date": "2024-01-29",

        "end_date": "2025-01-26",

        "as_of": "2026-11-04",
    }

    arguments = call["args"]

    if any(
        arguments.get(key) != value
        for key, value in expected.items()
    ):

        print("\nPROBE FAILED: incorrect arguments")

        return

    result = json.loads(

        selected[0].invoke(arguments)
    )

    print("\nTOOL RESULT")

    print(json.dumps(result, indent=2))

    if result["status"] == "success":

        print("\nPROBE PASSED")

    else:

        print("\nPROBE FAILED: tool unavailable")


if __name__ == "__main__":

    main()
