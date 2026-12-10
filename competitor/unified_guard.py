import json

from datetime import date
from decimal import Decimal

from competitor.financial_schemas import FinancialPeerResponse

from competitor.market_schemas import MarketPeerResponse

from competitor.qualitative_schemas import QualitativePeerResponse

from competitor.unified_schemas import ResearchDomain

from competitor.taxonomy import CompetitorStatus

from segments.schemas import DimensionalFact

from segments.historical_schemas import SegmentGrowthRow

from segments.calculations import (
    growth,
    growth_contribution,
    reconcile_revenue,
)

from market.tools.serialization import normalize_json


MAX_DOMAIN_PAYLOAD_BYTES = 2_000_000


RESPONSE_SCHEMAS = {

    ResearchDomain.FINANCIAL: FinancialPeerResponse,

    ResearchDomain.MARKET: MarketPeerResponse,

    ResearchDomain.QUALITATIVE: QualitativePeerResponse,
}


ACCEPTED = {
    CompetitorStatus.SUCCESS,
    CompetitorStatus.PARTIAL,
}


def validate_segment_evidence(payload, request):

    evidence = [
        DimensionalFact.model_validate(item)
        for item in payload.get("evidence", [])
    ]

    if not evidence:
        raise ValueError("Missing segment evidence")

    sources = {
        item.fact_id: item
        for item in evidence
    }

    if len(sources) != len(evidence):
        raise ValueError("Duplicate segment evidence")

    for item in evidence:

        if item.ticker != request.ticker:
            raise ValueError("Segment evidence scope mismatch")

        if not (
            item.end_date
            <= item.filing_date
            <= request.as_of
        ):
            raise ValueError("Segment evidence cutoff violation")

        if item.accession != payload["accession"]:
            raise ValueError("Segment accession mismatch")

        if item.filing_date.isoformat() != payload["filing_date"]:
            raise ValueError("Segment filing date mismatch")

    if len({
        item.document_sha256
        for item in evidence
    }) != 1:
        raise ValueError("Inconsistent document hashes")

    return sources


def validate_current_segments(payload, request, sources):

    rows = payload["segments"]

    members = [row["member"] for row in rows]

    if (
        set(members) != set(request.members)
        or len(members) != len(request.members)
    ):
        raise ValueError("Segment membership mismatch")

    values = []

    concept = "us-gaap:" + request.revenue_concept

    for row in rows:

        source = sources[row["revenue_fact_id"]]

        value = Decimal(str(row["revenue"]))

        if (
            source.value != value
            or source.metric != "revenue"
            or source.concept != concept
            or source.dimensions != {
                request.axis: row["member"]
            }
            or source.start_date != request.start_date
            or source.end_date != request.end_date
        ):
            raise ValueError("Segment revenue evidence mismatch")

        values.append(value)

    consolidated = [

        item

        for item in sources.values()

        if not item.dimensions

        and item.metric == "revenue"

        and item.concept == concept

        and item.start_date == request.start_date

        and item.end_date == request.end_date
    ]

    if len(consolidated) != 1:
        raise ValueError("Invalid consolidated evidence")

    expected = reconcile_revenue(
        values,
        consolidated[0].value,
    )

    if not expected["reconciled"]:
        raise ValueError("Segment reconciliation failed")

    for key, value in expected.items():

        actual = payload["reconciliation"][key]

        if isinstance(value, Decimal):

            if Decimal(str(actual)) != value:
                raise ValueError("Reconciliation mismatch")

        elif actual != value:
            raise ValueError("Reconciliation status mismatch")


def validate_historical_segments(payload, request, sources):

    rows = [
        SegmentGrowthRow.model_validate(row)
        for row in payload["segments"]
    ]

    if not rows:
        raise ValueError("Missing historical segments")

    if len({
        row.canonical_id for row in rows
    }) != len(rows):
        raise ValueError("Duplicate historical segment")

    prior_total = Decimal(str(payload["prior_revenue"]))

    current_total = Decimal(str(payload["current_revenue"]))

    for start, end, total in [
        (request.prior_start, request.prior_end, prior_total),
        (request.current_start, request.current_end, current_total),
    ]:

        consolidated = [

            source

            for source in sources.values()

            if not source.dimensions

            and source.metric == "revenue"

            and source.start_date == start

            and source.end_date == end
        ]

        if len(consolidated) != 1:
            raise ValueError("Missing consolidated evidence")

        if consolidated[0].value != total:
            raise ValueError("Consolidated value mismatch")

    for row in rows:

        prior = sources[row.prior_fact_id]

        current = sources[row.current_fact_id]

        if (
            prior.value != row.prior_revenue
            or current.value != row.current_revenue
            or prior.metric != "revenue"
            or current.metric != "revenue"
            or prior.start_date != request.prior_start
            or prior.end_date != request.prior_end
            or current.start_date != request.current_start
            or current.end_date != request.current_end
            or not prior.dimensions
            or prior.dimensions != current.dimensions
            or prior.concept != current.concept
        ):
            raise ValueError("Historical evidence mismatch")

        if row.revenue_change != (
            row.current_revenue - row.prior_revenue
        ):
            raise ValueError("Revenue change mismatch")

        if row.revenue_growth != growth(
            row.current_revenue,
            row.prior_revenue,
        ):
            raise ValueError("Growth calculation mismatch")

        if row.growth_contribution != growth_contribution(
            row.current_revenue,
            row.prior_revenue,
            prior_total,
        ):
            raise ValueError("Growth contribution mismatch")

    for values, total in [
        ([row.prior_revenue for row in rows], prior_total),
        ([row.current_revenue for row in rows], current_total),
    ]:

        if not reconcile_revenue(values, total)["reconciled"]:
            raise ValueError("Historical reconciliation failed")

    expected_growth = growth(current_total, prior_total)

    if Decimal(str(payload["consolidated_growth"])) != expected_growth:
        raise ValueError("Consolidated growth mismatch")

    explained = sum(
        (row.growth_contribution for row in rows),
        Decimal("0"),
    )

    if Decimal(str(payload["explained_growth"])) != explained:
        raise ValueError("Explained growth mismatch")

    if Decimal(str(payload["unexplained_growth"])) != (
        expected_growth - explained
    ):
        raise ValueError("Growth residual mismatch")


def validate_domain_output(domain, raw, request):

    if hasattr(raw, "model_dump"):

        payload = raw.model_dump(mode="python")

    elif isinstance(raw, dict):

        payload = raw

    else:

        raise ValueError("Unsupported response type")

    if domain in RESPONSE_SCHEMAS:

        validated = RESPONSE_SCHEMAS[domain].model_validate(
            payload
        )

        if validated.request != request:
            raise ValueError("Upstream request mismatch")

        payload = validated.model_dump(mode="json")

    else:

        payload = normalize_json(payload)

        if payload.get("request") != request.model_dump(
            mode="json"
        ):
            raise ValueError("Segment request mismatch")

    status = CompetitorStatus(payload["status"])

    if status not in ACCEPTED:

        return status, None, payload.get("warnings", [])

    if domain in {
        ResearchDomain.SEGMENT,
        ResearchDomain.HISTORICAL_SEGMENT,
    }:

        sources = validate_segment_evidence(
            payload,
            request,
        )

        if domain == ResearchDomain.SEGMENT:

            validate_current_segments(
                payload,
                request,
                sources,
            )

        else:

            validate_historical_segments(
                payload,
                request,
                sources,
            )

    payload = normalize_json(payload)

    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
    ).encode("utf-8")

    if len(encoded) > MAX_DOMAIN_PAYLOAD_BYTES:
        raise ValueError("Domain payload budget exceeded")

    return status, payload, payload.get("warnings", [])
