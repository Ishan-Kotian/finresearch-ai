from agents.financial_intent import (
    FinancialIntentRouter,
)


class DynamicFinancialToolSelector:

    def __init__(self, tools):

        self.tools = list(tools)

        self.router = FinancialIntentRouter()

        self.tool_map = {

            tool.name: tool

            for tool in self.tools
        }

    def select(self, question):

        plan = self.router.route(question)

        if not plan.selected_tools:

            return self.tools, plan

        missing = [

            name

            for name in plan.selected_tools

            if name not in self.tool_map
        ]

        if missing:

            plan.warnings.append(
                "Requested tools unavailable: "
                + ", ".join(missing)
            )

            return self.tools, plan

        selected = [

            self.tool_map[name]

            for name in plan.selected_tools
        ]

        return selected, plan
