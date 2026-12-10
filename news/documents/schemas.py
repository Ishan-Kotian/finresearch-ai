import hashlib
import re

from datetime import datetime
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from news.settings import COMPANY_CIKS
from news.temporal import normalize_utc
from news.identity import stable_hash

from news.documents.settings import (
    MAX_DOCUMENT_TEXT_LENGTH,
    MIN_DOCUMENT_TEXT_LENGTH,
    ALLOWED_EXTENSIONS,
)


def validate_sec_url(value):

    parsed = urlsplit(value)

    if (
        parsed.scheme != "https"
        or parsed.netloc != "www.sec.gov"
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Invalid SEC URL")

    if not re.fullmatch(
        r"/Archives/edgar/data/\d+/\d{18}/"
        r"[A-Za-z0-9_.-]+",
        parsed.path,
    ):
        raise ValueError("Invalid SEC archive path")

    filename = parsed.path.rsplit("/", 1)[-1]

    if filename in {".", ".."}:
        raise ValueError("Invalid filename")

    return value


class DocumentReference(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    article_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    ticker: str

    accession: str = Field(
        pattern=r"^\d{10}-\d{2}-\d{6}$"
    )

    document_type: str

    filename: str

    source_url: str

    description: str = Field(
        default="",
        max_length=2000,
    )

    published_at: datetime

    @field_validator("published_at")
    @classmethod
    def validate_timestamp(cls, value):
        return normalize_utc(value)

    @field_validator("source_url")
    @classmethod
    def validate_url(cls, value):
        return validate_sec_url(value)

    @model_validator(mode="after")
    def validate_reference(self):

        if self.ticker not in COMPANY_CIKS:
            raise ValueError("Unsupported ticker")

        if not re.fullmatch(
            r"[A-Za-z0-9_.-]+",
            self.filename,
        ):
            raise ValueError("Invalid filename")

        if not self.filename.lower().endswith(
            ALLOWED_EXTENSIONS
        ):
            raise ValueError("Unsupported document format")

        if not (
            self.document_type in {"8-K", "8-K/A"}
            or re.fullmatch(
                r"EX-99(?:\.\d+)?",
                self.document_type,
            )
        ):
            raise ValueError("Unsupported document type")

        cik = str(int(COMPANY_CIKS[self.ticker]))

        expected = (
            "https://www.sec.gov/Archives/edgar/data/"
            f"{cik}/"
            f"{self.accession.replace('-', '')}/"
            f"{self.filename}"
        )

        if self.source_url != expected:
            raise ValueError("Document scope mismatch")

        return self

    @property
    def document_id(self):

        return stable_hash({
            "article_id": self.article_id,
            "filename": self.filename,
        })


class ExtractedDocument(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    document_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    reference: DocumentReference

    downloaded_at: datetime

    raw_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    text_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    raw_bytes: int = Field(gt=0)

    text: str = Field(
        min_length=MIN_DOCUMENT_TEXT_LENGTH,
        max_length=MAX_DOCUMENT_TEXT_LENGTH,
    )

    character_count: int = Field(gt=0)

    word_count: int = Field(gt=0)

    content_rights: str = "unknown"

    parser_version: str = "1.0.0"

    @field_validator("downloaded_at")
    @classmethod
    def validate_timestamp(cls, value):
        return normalize_utc(value)

    @model_validator(mode="after")
    def validate_document(self):

        if self.document_id != self.reference.document_id:
            raise ValueError("Document identity mismatch")

        if self.downloaded_at < self.reference.published_at:
            raise ValueError("Invalid download timestamp")

        expected_hash = hashlib.sha256(
            self.text.encode("utf-8")
        ).hexdigest()

        if self.text_sha256 != expected_hash:
            raise ValueError("Text hash mismatch")

        if self.character_count != len(self.text):
            raise ValueError("Character count mismatch")

        if self.word_count != len(self.text.split()):
            raise ValueError("Word count mismatch")

        if self.content_rights != "unknown":
            raise ValueError("Content rights not established")

        return self
