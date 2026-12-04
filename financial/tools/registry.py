import time
import logging

from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, ValidationError

from financial.tools.handlers import (
    FinancialToolHandlers,
)

from financial.tools.schemas import (

    FinancialMetricInput,

    AnnualStatementInput,

    AnnualMetricInput,

    QuarterlyMetricInput,

    QuarterlyGrowthInput,

    ComparisonInput,

    FinancialToolResult,

    ToolStatus,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolDefinition:

    name: str

    description: str

    input_schema: type[BaseModel]

    handler: Callable


class FinancialToolRegistry:

    def __init__(self, handlers=None):

        self.handlers = (

            handlers

            if handlers is not None

            else FinancialToolHandlers()
        )

        self.tools = {}

        definitions = [

            (
                "get_financial_metric",
                "Retrieve an SEC financial fact for an exact "
                "reporting period and information cutoff.",
                FinancialMetricInput,
            ),

            (
                "get_financial_statement",
                "Reconstruct an annual financial statement "
                "with reported and derived metrics.",
                AnnualStatementInput,
            ),

            (
                "get_quarterly_financials",
                "Retrieve quarterly financial values for an "
                "additive metric after annual reconciliation.",
                AnnualMetricInput,
            ),

            (
                "calculate_annual_growth",
                "Calculate annual growth between consecutive "
                "fiscal years with SEC source provenance.",
                AnnualMetricInput,
            ),

            (
                "calculate_quarterly_growth",
                "Calculate reconciled quarterly YoY or QoQ growth.",
                QuarterlyGrowthInput,
            ),

            (
                "calculate_ttm",
                "Calculate trailing twelve-month financial "
                "values using four reconciled quarters.",
                QuarterlyMetricInput,
            ),

            (
                "compare_companies",
                "Compare financial metrics across companies "
                "and disclose fiscal-calendar differences.",
                ComparisonInput,
            ),

            (
                "reconcile_financials",
                "Compare annual financial values against "
                "the sum of four standalone quarters.",
                AnnualMetricInput,
            ),
        ]

        for name, description, schema in definitions:

            self.register(

                ToolDefinition(

                    name=name,

                    description=description,

                    input_schema=schema,

                    handler=getattr(
                        self.handlers,
                        name,
                    ),
                )
            )

    def register(self, definition):

        if definition.name in self.tools:

            raise ValueError(
                f"Duplicate tool: {definition.name}"
            )

        self.tools[definition.name] = definition

    def list_tools(self):

        return [

            {

                "name": definition.name,

                "description": definition.description,

                "parameters": (
                    definition.input_schema
                    .model_json_schema()
                ),
            }

            for definition in self.tools.values()
        ]

    def execute(self, name, arguments):

        started = time.perf_counter()

        def finish(result):

            result.latency_ms = (

                time.perf_counter() - started

            ) * 1000

            return result

        definition = self.tools.get(name)

        if definition is None:

            return finish(

                FinancialToolResult(

                    tool_name=name,

                    status=ToolStatus.ERROR,

                    warnings=["Unknown financial tool"],
                )
            )

        try:

            request = definition.input_schema.model_validate(
                arguments
            )

            result = definition.handler(request)

            return finish(result)

        except ValidationError as exc:

            return finish(

                FinancialToolResult(

                    tool_name=name,

                    status=ToolStatus.ERROR,

                    warnings=[
                        "Invalid tool arguments"
                    ],

                    data={

                        "errors": exc.errors(

                            include_url=False,

                            include_context=False,

                            include_input=False,
                        )
                    },
                )
            )

        except ValueError as exc:

            return finish(

                FinancialToolResult(

                    tool_name=name,

                    status=ToolStatus.ERROR,

                    warnings=[str(exc)],
                )
            )

        except Exception:

            logger.exception(
                "Financial tool execution failed: %s",
                name,
            )

            return finish(

                FinancialToolResult(

                    tool_name=name,

                    status=ToolStatus.ERROR,

                    warnings=[
                        "Internal financial tool error"
                    ],
                )
            )
