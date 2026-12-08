import json


class UnifiedRiskIntegrityError(ValueError):
    pass


def canonical_payload(item):

    return json.dumps(
        item.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def merge_records(target, records, identity_field):

    for item in records:

        key = getattr(item, identity_field)

        if key in target:

            if (
                canonical_payload(target[key])
                != canonical_payload(item)
            ):

                raise UnifiedRiskIntegrityError(
                    f"Conflicting identity: {key}"
                )

            continue

        target[key] = item.model_copy(deep=True)


def select_referenced_evidence(
    evidence,
    indicators,
    findings,
):

    referenced = {
        key
        for item in indicators + findings
        for key in item.evidence_ids
    }

    missing = referenced - set(evidence)

    if missing:

        raise UnifiedRiskIntegrityError(
            "Missing referenced evidence"
        )

    return [
        evidence[key]
        for key in sorted(referenced)
    ]
