import re
import unicodedata

from typing import TypeVar, Sequence


CLAIM_DEDUP_VERSION = "1.0.0"

T = TypeVar("T")


def normalize_claim(text: str) -> str:

    text = unicodedata.normalize(
        "NFC", text
    )

    text = text.casefold()

    text = re.sub(
        r"\s+", " ", text
    ).strip()

    text = text.rstrip(".!?").strip()

    return text


def deduplicate_claims(
    claims: Sequence[T],
) -> list[T]:

    unique = {}

    for claim in claims:

        key = normalize_claim(
            claim.claim
        )

        if not key:
            raise ValueError(
                "Cannot deduplicate empty claim"
            )

        if key not in unique:

            unique[key] = claim.model_copy(
                deep=True
            )

            continue

        existing = unique[key]

        combined_ids = list(
            dict.fromkeys(
                existing.evidence_ids
                + claim.evidence_ids
            )
        )

        unique[key] = existing.model_copy(
            update={
                "evidence_ids": combined_ids
            }
        )

    return list(unique.values())
