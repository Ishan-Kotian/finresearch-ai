import hashlib
import json
import re
import unicodedata


def normalize_text(text: str) -> str:

    text = unicodedata.normalize(
        "NFKC",
        text,
    )

    return re.sub(
        r"\s+",
        " ",
        text,
    ).strip()


def stable_hash(value) -> str:

    serialized = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def make_article_id(
    source_name: str,
    source_record_id: str,
) -> str:

    return stable_hash({
        "source_name": normalize_text(
            source_name
        ).lower(),
        "source_record_id": normalize_text(
            source_record_id
        ),
    })


def make_content_hash(
    title: str,
    summary: str | None = None,
) -> str:

    return stable_hash({
        "title": normalize_text(title),
        "summary": normalize_text(
            summary or ""
        ),
    })
