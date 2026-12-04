import json
import hashlib

from datetime import date

from pydantic import ValidationError

from agents.financial_schemas import (
    FinancialToolExecution,
)


def fingerprint_call(name, arguments):

    payload = json.dumps(
        {
            "name": name,
            "arguments": arguments,
        },
        sort_keys=True,
        default=str,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


class FinancialToolGuard:

    def __init__(self, registry):

        self.registry = registry

    @staticmethod
    def reject(call, reason, status="blocked"):

        return FinancialToolExecution(

            call_id=str(call.get("id", "")),

            tool_name=str(call.get("name", "")),

            arguments=(
                call.get("args", {})
                if isinstance(call.get("args"), dict)
                else {}
            ),

            status=status,

            executed=False,

            warnings=[reason],
        )

    def execute(self, call, request, seen):

        name = call.get("name")

        arguments = call.get("args")

        # 1. Validate tool identity.

        if not isinstance(name, str):

            return self.reject(
                call,
                "Invalid tool name",
                "error",
            )

        if name not in self.registry.tools:

            return self.reject(
                call,
                "Unregistered financial tool",
            )

        # 2. Validate argument container.

        if not isinstance(arguments, dict):

            return self.reject(
                call,
                "Invalid tool arguments",
                "error",
            )

        # 3. Enforce trusted cutoff BEFORE schema validation.

        raw_cutoff = arguments.get("as_of")

        try:

            cutoff = date.fromisoformat(
                str(raw_cutoff)
            )

        except (TypeError, ValueError):

            return self.reject(
                call,
                "Missing or invalid information cutoff",
            )

        if cutoff != request.as_of:

            return self.reject(
                call,
                "Information cutoff differs from trusted request",
            )

        # 4. Validate the financial tool schema.

        definition = self.registry.tools[name]

        try:

            validated = definition.input_schema.model_validate(
                arguments
            )

        except ValidationError:

            return self.reject(
                call,
                "Financial tool schema validation failed",
                "error",
            )

        payload = validated.model_dump(mode="json")

        # 5. Recheck normalized cutoff.

        try:

            normalized_cutoff = date.fromisoformat(
                payload["as_of"]
            )

        except (KeyError, TypeError, ValueError):

            return self.reject(
                call,
                "Invalid normalized information cutoff",
            )

        if normalized_cutoff != request.as_of:

            return self.reject(
                call,
                "Normalized cutoff differs from trusted request",
            )

        # 6. Enforce company scope.

        companies = set()

        if "ticker" in payload:

            companies.add(payload["ticker"])

        if "tickers" in payload:

            companies.update(payload["tickers"])

        if not companies:

            return self.reject(
                call,
                "Missing company scope",
            )

        if not companies.issubset(set(request.tickers)):

            return self.reject(
                call,
                "Company outside trusted research scope",
            )

        # 7. Prevent duplicate execution.

        key = fingerprint_call(name, payload)

        if key in seen:

            return self.reject(
                call,
                "Duplicate tool call",
                "duplicate",
            )

        seen.add(key)

        # 8. Execute the validated financial tool.

        result = self.registry.execute(
            name,
            payload,
        )

        return FinancialToolExecution(

            call_id=str(call.get("id", "")),

            tool_name=name,

            arguments=payload,

            status=result.status.value,

            executed=True,

            data=result.data,

            warnings=result.warnings,

            latency_ms=result.latency_ms,
        )
