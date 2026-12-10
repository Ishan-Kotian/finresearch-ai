import hashlib
import json

from competitor.qualitative_schemas import (
    CompetitiveEvidence,
    CompetitiveFinding,
)

from competitor.qualitative_taxonomy import (
    SWOT_MAPPING,
)

from agents.tools.sec_guard import (
    validate_sec_evidence,
)


def stable_hash(payload):

    encoded = json.dumps(

        payload,

        sort_keys=True,

        separators=(",", ":"),

        ensure_ascii=False,

        allow_nan=False,

    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def normalize_claim(value):

    return " ".join(
        value.lower().split()
    ).rstrip(".")


def normalize_source(source):

    payload = source.model_dump(
        mode="json"
    )

    payload.pop("evidence_id")

    content_hash = hashlib.sha256(
        source.text.encode("utf-8")
    ).hexdigest()

    evidence_id = "CE-" + stable_hash(
        payload
    )

    return CompetitiveEvidence(

        evidence_id=evidence_id,

        **payload,

        content_sha256=content_hash,
    )


def extract_verified_findings(
    task,
    request,
    response,
):

    if response.status.value not in {
        "success",
        "partial",
    }:

        return [], []

    if not response.telemetry.verification_performed:

        raise ValueError(
            "Upstream verification was not performed"
        )

    if response.as_of != request.as_of:

        raise ValueError("Upstream cutoff mismatch")

    if response.question != task.question:

        raise ValueError("Upstream question mismatch")

    if response.tickers != [task.ticker]:

        raise ValueError("Upstream company scope mismatch")

    telemetry = response.telemetry

    if any([

        telemetry.cutoff_violations,

        telemetry.scope_violations,

        telemetry.citation_violations,
    ]):

        raise ValueError(
            "Upstream evidence violations detected"
        )

    audit = validate_sec_evidence(

        sources=response.sources,

        claims=response.claims,

        tickers=[task.ticker],

        as_of=request.as_of,

        start_date=request.start_date,
    )

    if not audit["valid"]:

        raise ValueError("SEC evidence validation failed")

    source_map = {}

    for source in response.sources:

        normalized = normalize_source(source)

        source_map[source.evidence_id] = normalized

    findings = []

    selected_sources = {}

    seen = set()

    for claim in response.claims:

        text = claim.get("claim", "")

        if not isinstance(text, str):

            raise ValueError("Invalid claim text")

        text = text.strip()

        if not text:

            continue

        evidence_ids = sorted({

            source_map[old_id].evidence_id

            for old_id in claim["evidence_ids"]
        })

        key = (

            normalize_claim(text),

            tuple(evidence_ids),
        )

        if key in seen:

            continue

        seen.add(key)

        finding_id = "CF-" + stable_hash({

            "task_id": task.task_id,

            "ticker": task.ticker,

            "dimension": task.dimension.value,

            "claim": normalize_claim(text),

            "evidence_ids": evidence_ids,
        })

        finding = CompetitiveFinding(

            finding_id=finding_id,

            task_id=task.task_id,

            ticker=task.ticker,

            dimension=task.dimension,

            claim=text,

            evidence_ids=evidence_ids,

            swot_category=SWOT_MAPPING.get(
                task.dimension
            ),
        )

        findings.append(finding)

        for old_id in claim["evidence_ids"]:

            source = source_map[old_id]

            selected_sources[
                source.evidence_id
            ] = source

    return findings, list(
        selected_sources.values()
    )
