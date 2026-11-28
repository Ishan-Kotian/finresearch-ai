import hashlib

import tiktoken

from pydantic import BaseModel, Field

from config.settings import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    MIN_CHUNK_TOKENS,
    TOKENIZER_NAME,
)

from rag.document_parser import FinancialDocument


# ==========================================
# FINANCIAL CHUNK SCHEMA
# ==========================================

class FinancialChunk(BaseModel):

    chunk_id: str
    document_id: str

    ticker: str
    form: str

    filing_date: str
    report_date: str | None = None

    accession: str
    source_url: str

    section_name: str
    section_index: int = Field(ge=0)
    chunk_index: int = Field(ge=0)

    token_count: int = Field(gt=0)

    text: str = Field(min_length=1)


# ==========================================
# INITIALIZE TOKENIZER
# ==========================================

tokenizer = tiktoken.get_encoding(
    TOKENIZER_NAME
)


def count_tokens(text: str) -> int:

    return len(
        tokenizer.encode(
            text,
            disallowed_special=()
        )
    )


# ==========================================
# GENERATE UNIQUE CHUNK IDENTIFIER
# ==========================================

def generate_chunk_id(
    document_id: str,
    section_index: int,
    chunk_index: int,
    text: str
) -> str:

    raw_id = (
        f"{document_id}|"
        f"{section_index}|"
        f"{chunk_index}|"
        f"{text}"
    )

    return hashlib.sha256(
        raw_id.encode("utf-8")
    ).hexdigest()


# ==========================================
# TOKEN-BASED SLIDING WINDOW
# ==========================================

def split_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> list[str]:

    if chunk_size <= 0:

        raise ValueError(
            "Chunk size must be positive"
        )

    if not 0 <= overlap < chunk_size:

        raise ValueError(
            "Overlap must be smaller than chunk size"
        )

    if not text.strip():

        return []

    tokens = tokenizer.encode(
        text,
        disallowed_special=()
    )

    chunks = []

    start = 0

    while start < len(tokens):

        end = min(
            start + chunk_size,
            len(tokens)
        )

        # Avoid splitting a Unicode character
        # across token boundaries.

        while end > start:

            try:

                chunk_text = tokenizer.decode(
                    tokens[start:end],
                    errors="strict"
                ).strip()

                break

            except UnicodeDecodeError:

                end -= 1

        else:

            raise ValueError(
                "Unable to decode token window"
            )

        if chunk_text:

            chunks.append(chunk_text)

        if end == len(tokens):

            break

        next_start = max(
            start + 1,
            end - overlap
        )

        # Ensure the next window starts at a
        # valid UTF-8 character boundary.

        while next_start < end:

            try:

                tokenizer.decode(
                    tokens[next_start:end],
                    errors="strict"
                )

                break

            except UnicodeDecodeError:

                next_start += 1

        start = next_start

    return chunks


# ==========================================
# SECTION-AWARE DOCUMENT CHUNKING
# ==========================================

def chunk_document(
    document: FinancialDocument
) -> list[FinancialChunk]:

    output = []

    for section_index, section in enumerate(
        document.sections
    ):

        text_chunks = split_text(
            section.text
        )

        for chunk_index, text in enumerate(
            text_chunks
        ):

            token_count = count_tokens(text)

            # Ignore very short standalone sections.
            # Preserve short trailing chunks.

            if (
                token_count < MIN_CHUNK_TOKENS
                and len(text_chunks) == 1
            ):

                continue

            chunk = FinancialChunk(

                chunk_id=generate_chunk_id(
                    document.document_id,
                    section_index,
                    chunk_index,
                    text
                ),

                document_id=document.document_id,

                ticker=document.ticker,

                form=document.form,

                filing_date=document.filing_date,

                report_date=document.report_date,

                accession=document.accession,

                source_url=document.source_url,

                section_name=section.section_name,

                section_index=section_index,

                chunk_index=chunk_index,

                token_count=token_count,

                text=text
            )

            output.append(chunk)

    return output