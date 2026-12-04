import json
import time

from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, ValidationError

from market.tools.schemas import (
    MarketToolResult,
    MarketToolStatus,
)


@dataclass(frozen=True)
class MarketToolDefinition:

    name: str

    description: str

    input_schema: type[BaseModel]

    handler: Callable


class MarketToolRegistry:

    def __init__(self):

        self.tools = {}

    def register(self, definition):

        if definition.name in self.tools:

            raise ValueError(
                f"Duplicate tool: {definition.name}"
            )

        self.tools[definition.name] = definition

    def list_tools(self):

        return [

            {
                "name": tool.name,

                "description": tool.description,

                "parameters": (
                    tool.input_schema
                    .model_json_schema()
                ),
            }

            for tool in self.tools.values()
        ]

    def execute(self, name, arguments):

        started = time.perf_counter()

        def response(status, **kwargs):

            return MarketToolResult(

                tool_name=name,

                status=status,

                latency_ms=(
                    time.perf_counter() - started
                ) * 1000,

                **kwargs,
            )

        definition = self.tools.get(name)

        if definition is None:

            return response(

                MarketToolStatus.BLOCKED,

                warnings=["Unknown market tool"],
            )

        if not isinstance(arguments, dict):

            return response(

                MarketToolStatus.BLOCKED,

                warnings=[
                    "Arguments must be a dictionary"
                ],
            )

        unknown_fields = (
            set(arguments)
            - set(definition.input_schema.model_fields)
        )

        if unknown_fields:

            return response(

                MarketToolStatus.BLOCKED,

                warnings=[
                    "Unexpected arguments: "
                    + ", ".join(sorted(unknown_fields))
                ],
            )

        try:

            request = (
                definition.input_schema
                .model_validate(arguments)
            )

        except ValidationError:

            return response(

                MarketToolStatus.BLOCKED,

                warnings=[
                    "Market tool input validation failed"
                ],
            )

        try:

            result = definition.handler(request)

            payload = result.model_dump(
                mode="python"
            )

            status = payload.pop("status")

            status = getattr(
                status,
                "value",
                status,
            )

            warnings = payload.pop(
                "warnings", []
            )

            limitations = payload.pop(
                "limitations", []
            )

            payload.pop("latency_ms", None)

            payload.pop("version", None)

            status_map = {

                "success": MarketToolStatus.SUCCESS,

                "partial": MarketToolStatus.PARTIAL,

                "unavailable": MarketToolStatus.UNAVAILABLE,

                "blocked": MarketToolStatus.BLOCKED,

                "error": MarketToolStatus.ERROR,

                "failed": MarketToolStatus.ERROR,
            }

            mapped_status = status_map.get(
                status,
                MarketToolStatus.ERROR,
            )

            if mapped_status not in {

                MarketToolStatus.SUCCESS,

                MarketToolStatus.PARTIAL,
            }:

                return response(

                    mapped_status,

                    warnings=warnings,

                    limitations=limitations,
                )

            # Reject NaN and Infinity before publication.
            # Do not silently convert invalid metrics.

            from market.tools.serialization import normalize_json
            from market.tools.handlers import ProjectedMarketResponse

            if isinstance(result, ProjectedMarketResponse):
                payload = payload["payload"]

            payload = normalize_json(payload)

            json.dumps(payload, allow_nan=False)

            return response(

                mapped_status,

                data=payload,

                warnings=warnings,

                limitations=limitations,
            )

        except Exception:

            return response(

                MarketToolStatus.ERROR,

                warnings=[
                    "Market tool execution failed"
                ],
            )
