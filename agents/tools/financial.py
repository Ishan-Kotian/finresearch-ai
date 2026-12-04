import json

from langchain_core.tools import StructuredTool

from financial.tools.registry import (
    FinancialToolRegistry,
)


def build_financial_tools(registry=None):

    if registry is None:
        registry = FinancialToolRegistry()

    tools = []

    def make_handler(tool_name):

        def execute(**kwargs):

            response = registry.execute(
                tool_name,
                kwargs,
            )

            return json.dumps(
                response.model_dump(mode="json"),
                ensure_ascii=False,
            )

        return execute

    for definition in registry.tools.values():

        tool = StructuredTool.from_function(

            func=make_handler(definition.name),

            name=definition.name,

            description=definition.description,

            args_schema=definition.input_schema,

            infer_schema=False,
        )

        tools.append(tool)

    return tools
