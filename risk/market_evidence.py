import hashlib
import json

from pathlib import Path

from risk.schemas import RiskEvidence

from risk.taxonomy import RiskEvidenceType


def file_sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def observations_sha256(observations):

    payload = [
        row.model_dump(mode="json")
        for row in observations
    ]

    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(
        encoded
    ).hexdigest()


def build_market_evidence(
    request,
    history,
    calendar_audit,
    artifact_hash,
):

    observation_hash = observations_sha256(
        history.observations
    )

    identity = "|".join([
        request.ticker,
        str(request.start_date),
        str(request.end_date),
        str(request.as_of),
        request.price_type.value,
        observation_hash,
        artifact_hash or "in-memory",
    ])

    evidence_id = "MKT-" + hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()[:32]

    return RiskEvidence(
        evidence_id=evidence_id,
        ticker=request.ticker,
        source_type=RiskEvidenceType.MARKET,
        source_name="Validated historical market dataset",
        observation_date=history.last_observation,

        # Historical vendor availability is unknown.
        available_date=None,

        source_reference=(
            f"sha256:{artifact_hash}"
            if artifact_hash
            else f"observations:{observation_hash}"
        ),

        metadata={
            "artifact_sha256": artifact_hash,
            "observations_sha256": observation_hash,
            "price_type": request.price_type.value,
            "requested_start": str(request.start_date),
            "requested_end": str(request.end_date),
            "information_cutoff": str(request.as_of),
            "first_observation": str(
                history.first_observation
            ),
            "last_observation": str(
                history.last_observation
            ),
            "observations": len(
                history.observations
            ),
            "return_observations": max(
                0,
                len(history.observations) - 1,
            ),
            "expected_sessions": (
                calendar_audit.expected_sessions
            ),
            "calendar_complete": (
                calendar_audit.complete
            ),
            "point_in_time_vendor_verified": False,
        },
    )
