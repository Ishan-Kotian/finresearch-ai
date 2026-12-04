import json

from agents.settings import (
    FINANCIAL_AGENT_MAX_TOOL_MESSAGE_CHARS,
)


def collect_sources(value):

    sources = {}

    def visit(item):

        if isinstance(item, dict):

            if (
                isinstance(item.get("source_url"), str)
                and item.get("accession")
            ):

                source = {

                    key: item[key]

                    for key in (

                        "ticker",
                        "metric",
                        "value",
                        "unit",
                        "start_date",
                        "end_date",
                        "filed_date",
                        "accession",
                        "form",
                        "source_url",
                    )

                    if key in item
                }

                key = json.dumps(
                    source,
                    sort_keys=True,
                    default=str,
                )

                sources[key] = source

            for child in item.values():

                visit(child)

        elif isinstance(item, list):

            for child in item:

                visit(child)

    visit(value)

    return list(sources.values())


def compact_tool_result(execution):

    omitted = {
        "history",
        "sources",
        "source_url",
        "accession",
        "reconciliation",
    }

    def compact(value):

        if isinstance(value, dict):

            return {

                key: compact(item)

                for key, item in value.items()

                if key not in omitted
            }

        if isinstance(value, list):

            return [
                compact(item)
                for item in value
            ]

        return value

    payload = {

        "tool": execution.tool_name,

        "status": execution.status,

        "data": compact(execution.data),

        "warnings": execution.warnings,
    }

    serialized = json.dumps(
        payload,
        default=str,
    )

    if len(serialized) > FINANCIAL_AGENT_MAX_TOOL_MESSAGE_CHARS:

        serialized = json.dumps({

            "tool": execution.tool_name,

            "status": execution.status,

            "message": (
                "Full financial evidence retained in application "
                "state. Result too large for model context."
            ),

            "warnings": execution.warnings,
        })

    return serialized


def render_evidence_report(executions):

    lines = []

    for execution in executions:

        lines.append(
            f"{execution.tool_name}: {execution.status}"
        )

        if execution.status in {"success", "partial"}:

            lines.append(
                json.dumps(
                    execution.data,
                    indent=2,
                    default=str,
                )
            )

        for warning in execution.warnings:

            lines.append(f"Warning: {warning}")

    if not lines:

        return "No financial evidence was retrieved."

    return "\n\n".join(lines)
