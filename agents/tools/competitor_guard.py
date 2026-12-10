import json

from competitor.unified_schemas import (
    UnifiedCompetitorResponse,
)

from competitor.unified_guard import (
    validate_domain_output,
)

from competitor.taxonomy import CompetitorStatus

from agents.competitor_settings import (
    MAX_PAYLOAD_BYTES,
)


ACCEPTED = {
    CompetitorStatus.SUCCESS,
    CompetitorStatus.PARTIAL,
}


def validate_agent_request(request):

    research = request.research

    context = request.context

    if research.as_of != context.as_of:

        raise ValueError(
            "Research cutoff differs from trusted cutoff"
        )

    if not set(research.tickers).issubset(
        context.allowed_tickers
    ):

        raise ValueError(
            "Research company outside trusted scope"
        )

    if not research.requested_domains:

        raise ValueError("Empty research plan")

    return True


def validate_competitor_output(raw, agent_request):

    validate_agent_request(agent_request)

    if hasattr(raw, "model_dump"):

        payload = raw.model_dump(mode="python")

    elif isinstance(raw, dict):

        payload = raw

    else:

        raise ValueError("Unsupported engine response")

    result = UnifiedCompetitorResponse.model_validate(
        payload
    )

    if result.request != agent_request.research:

        raise ValueError("Engine research request mismatch")

    if result.request.as_of != agent_request.context.as_of:

        raise ValueError("Engine cutoff mismatch")

    if not set(result.request.tickers).issubset(
        agent_request.context.allowed_tickers
    ):

        raise ValueError("Engine company scope mismatch")

    for item in result.results:

        if item.status not in ACCEPTED:

            if item.data is not None:
                raise ValueError("Rejected domain contains data")

            continue

        domain_request = getattr(
            agent_request.research,
            item.domain.value,
        )

        status, data, _ = validate_domain_output(
            item.domain,
            item.data,
            domain_request,
        )

        if status != item.status:

            raise ValueError("Nested domain status mismatch")

        if data != item.data:

            raise ValueError("Nested domain payload mismatch")

    encoded = json.dumps(
        result.model_dump(mode="json"),
        allow_nan=False,
        ensure_ascii=False,
    ).encode("utf-8")

    payload_bytes = len(encoded)

    if payload_bytes > MAX_PAYLOAD_BYTES:

        raise ValueError("Agent payload budget exceeded")

    return result, payload_bytes
