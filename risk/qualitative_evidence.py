import hashlib
import json

from risk.schemas import RiskEvidence

from risk.taxonomy import RiskEvidenceType

from agents.tools.sec_guard import (
    validate_sec_evidence,
)


class QualitativeIntegrityError(ValueError):
    pass


def stable_hash(payload):

    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(
        encoded
    ).hexdigest()


def validate_task_result(result, task):

    if result.tickers != [task.ticker]:

        raise QualitativeIntegrityError(
            "SEC response company scope mismatch"
        )

    if result.as_of != task.end_date:

        raise QualitativeIntegrityError(
            "SEC response cutoff mismatch"
        )

    if result.question != task.question:

        raise QualitativeIntegrityError(
            "SEC response question mismatch"
        )

    if any([
        result.telemetry.cutoff_violations,
        result.telemetry.scope_violations,
        result.telemetry.citation_violations,
    ]):

        raise QualitativeIntegrityError(
            "Upstream SEC integrity violation"
        )

    audit = validate_sec_evidence(
        sources=result.sources,
        claims=result.claims,
        tickers=[task.ticker],
        as_of=task.end_date,
        start_date=task.start_date,
    )

    if not audit["valid"]:

        raise QualitativeIntegrityError(
            "SEC evidence validation failed"
        )

    if result.claims:

        if not result.telemetry.verification_performed:

            raise QualitativeIntegrityError(
                "Claims were not verified"
            )

        if (
            result.telemetry.verified_claims
            != len(result.claims)
        ):

            raise QualitativeIntegrityError(
                "Verified claim count mismatch"
            )


def convert_sec_evidence(source):

    payload = source.model_dump(mode="json")

    identity = {
        "ticker": source.ticker,
        "document_id": source.document_id,
        "chunk_id": source.chunk_id,
        "filing_date": str(source.filing_date),
        "source_url": source.source_url,
        "text": source.text,
    }

    evidence_id = (
        "SEC-" + stable_hash(identity)[:32]
    )

    if len(source.text) > 5000:

        raise QualitativeIntegrityError(
            "Evidence excerpt exceeds schema limit"
        )

    return RiskEvidence(
        evidence_id=evidence_id,
        ticker=source.ticker,
        source_type=RiskEvidenceType.SEC,
        source_name=f"SEC {source.form} filing",
        observation_date=source.filing_date,
        available_date=source.filing_date,
        source_url=source.source_url,
        source_reference=source.document_id,
        excerpt=source.text,
        metadata={
            "form": source.form,
            "section_name": source.section_name,
            "chunk_id": source.chunk_id,
            "document_id": source.document_id,
            "source_sha256": stable_hash(payload),
            "verification_method": (
                "upstream automated claim verification"
            ),
        },
    )
