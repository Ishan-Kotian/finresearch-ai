import re


def normalize_claim(text):

    return re.sub(
        r"\s+",
        " ",
        text.lower().strip(),
    ).rstrip(".")


def aggregate_sec_results(responses):

    sources = []

    claims = []

    source_registry = {}

    seen_claims = set()

    for response in responses:

        if response.status.value not in {
            "success",
            "partial",
        }:
            continue

        if not response.telemetry.verification_performed:
            continue

        mapping = {}

        for source in response.sources:

            key = (
                source.ticker,
                source.document_id,
                source.chunk_id,
                source.text,
            )

            if key not in source_registry:

                new_id = f"E{len(sources) + 1:04d}"

                source_registry[key] = new_id

                sources.append(
                    source.model_copy(
                        update={
                            "evidence_id": new_id
                        }
                    )
                )

            mapping[source.evidence_id] = (
                source_registry[key]
            )

        for claim in response.claims:

            text = claim.get(
                "claim",
                "",
            ).strip()

            old_ids = claim.get(
                "evidence_ids",
                [],
            )

            if not text or not old_ids:
                continue

            if any(
                evidence_id not in mapping
                for evidence_id in old_ids
            ):
                continue

            new_ids = sorted({
                mapping[evidence_id]
                for evidence_id in old_ids
            })

            key = (
                normalize_claim(text),
                tuple(new_ids),
            )

            if key in seen_claims:
                continue

            seen_claims.add(key)

            claims.append({
                "claim": text,
                "evidence_ids": new_ids,
            })

    cited_ids = {
        evidence_id
        for claim in claims
        for evidence_id in claim["evidence_ids"]
    }

    sources = [
        source
        for source in sources
        if source.evidence_id in cited_ids
    ]

    return claims, sources
