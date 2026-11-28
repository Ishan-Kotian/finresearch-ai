import json
import logging
import time

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from tqdm import tqdm

from config.settings import (
    COMPANIES,
    SEC_DIR,
    FILINGS_DIR,
    DOCUMENTS_DIR,
    CHUNKS_DIR,
)

from rag.document_parser import parse_document
from rag.chunker import chunk_document


# ==========================================
# LOGGING CONFIGURATION
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(message)s"
    ),
)

logger = logging.getLogger(__name__)


# ==========================================
# LOAD SEC FILING METADATA
# ==========================================

def load_filing_metadata() -> list[dict]:

    all_records = []

    for ticker in COMPANIES:

        index_path = (
            SEC_DIR / f"{ticker}_filing_index.json"
        )

        if not index_path.exists():

            raise FileNotFoundError(
                f"Missing filing index: {index_path}"
            )

        with index_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            records = json.load(file)

        logger.info(
            "%s: %s filings discovered",
            ticker,
            len(records)
        )

        all_records.extend(records)

    if not all_records:

        raise ValueError(
            "No SEC filing metadata found"
        )

    # Prevent duplicate document processing.

    unique_records = {}

    for record in all_records:

        key = (
            record["ticker"],
            record["accession"]
        )

        unique_records[key] = record

    return list(unique_records.values())


# ==========================================
# ATOMIC JSON WRITER
# ==========================================

def write_json_atomic(
    data,
    output_path: Path
):

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )

    temporary_path.replace(output_path)


# ==========================================
# ATOMIC PARQUET WRITER
# ==========================================

def write_parquet_atomic(
    dataframe: pd.DataFrame,
    output_path: Path
):

    temporary_path = output_path.with_suffix(
        ".parquet.tmp"
    )

    dataframe.to_parquet(
        temporary_path,
        index=False,
        engine="pyarrow",
        coerce_timestamps="us",
        allow_truncated_timestamps=True
    )

    temporary_path.replace(output_path)


# ==========================================
# PROCESS INDIVIDUAL SEC DOCUMENT
# ==========================================

def process_filing(
    metadata: dict
) -> tuple[dict, list[dict]]:

    html_path = (
        FILINGS_DIR / metadata["local_path"]
    )

    if not html_path.exists():

        raise FileNotFoundError(
            f"Missing SEC HTML file: {html_path}"
        )

    # Parse original HTML document.

    document = parse_document(
        html_path,
        metadata
    )

    # Generate financial chunks.

    chunks = chunk_document(document)

    if not chunks:

        raise ValueError(
            f"No chunks generated: {html_path}"
        )

    # Save structured financial document.

    document_path = (
        DOCUMENTS_DIR
        / f"{document.document_id}.json"
    )

    write_json_atomic(
        document.model_dump(),
        document_path
    )

    # Create document inventory record.

    document_record = {

        "document_id": document.document_id,

        "ticker": document.ticker,

        "cik": document.cik,

        "form": document.form,

        "filing_date": document.filing_date,

        "report_date": document.report_date,

        "accession": document.accession,

        "source_url": document.source_url,

        "section_count": len(
            document.sections
        ),

        "chunk_count": len(chunks),

        "character_count": sum(
            len(section.text)
            for section in document.sections
        ),

        "total_chunk_tokens": sum(
            chunk.token_count
            for chunk in chunks
        ),
    }

    chunk_records = [
        chunk.model_dump()
        for chunk in chunks
    ]

    return document_record, chunk_records


# ==========================================
# CORPUS DATA QUALITY VALIDATION
# ==========================================

def validate_corpus(
    documents: pd.DataFrame,
    chunks: pd.DataFrame
):

    logger.info(
        "Running corpus data quality checks"
    )

    if documents.empty:

        raise ValueError(
            "Document inventory is empty"
        )

    if chunks.empty:

        raise ValueError(
            "Financial chunk corpus is empty"
        )

    if documents["document_id"].duplicated().any():

        raise ValueError(
            "Duplicate document IDs detected"
        )

    if chunks["chunk_id"].duplicated().any():

        raise ValueError(
            "Duplicate chunk IDs detected"
        )

    required_columns = [

        "chunk_id",
        "document_id",
        "ticker",
        "form",
        "filing_date",
        "accession",
        "source_url",
        "section_name",
        "token_count",
        "text",
    ]

    for column in required_columns:

        if chunks[column].isna().any():

            raise ValueError(
                f"Missing values in column: {column}"
            )

    if chunks["text"].str.strip().eq("").any():

        raise ValueError(
            "Empty chunk text detected"
        )

    if (chunks["token_count"] <= 0).any():

        raise ValueError(
            "Invalid token counts detected"
        )

    if not chunks["source_url"].str.startswith(
        "https://www.sec.gov/"
    ).all():

        raise ValueError(
            "Invalid SEC source URLs detected"
        )

    # Validate relationships between
    # documents and chunks.

    valid_document_ids = set(
        documents["document_id"]
    )

    chunk_document_ids = set(
        chunks["document_id"]
    )

    if not chunk_document_ids.issubset(
        valid_document_ids
    ):

        raise ValueError(
            "Orphan chunks detected"
        )

    # Validate document-level chunk counts.

    actual_counts = (
        chunks.groupby("document_id")
        .size()
        .sort_index()
    )

    expected_counts = (
        documents.set_index("document_id")
        ["chunk_count"]
        .sort_index()
    )

    if not actual_counts.equals(
        expected_counts
    ):

        raise ValueError(
            "Document chunk counts do not match"
        )

    logger.info(
        "All corpus quality checks passed"
    )


# ==========================================
# SAVE CORPUS OUTPUTS
# ==========================================

def save_corpus(
    documents: pd.DataFrame,
    chunks: pd.DataFrame
):

    inventory_path = (
        DOCUMENTS_DIR
        / "document_inventory.parquet"
    )

    parquet_path = (
        CHUNKS_DIR
        / "financial_chunks.parquet"
    )

    jsonl_path = (
        CHUNKS_DIR
        / "financial_chunks.jsonl"
    )

    # Save document inventory.

    write_parquet_atomic(
        documents,
        inventory_path
    )

    # Save financial chunks as Parquet.

    write_parquet_atomic(
        chunks,
        parquet_path
    )

    # Save JSONL for LLM and embedding workflows.

    temporary_jsonl = jsonl_path.with_suffix(
        ".jsonl.tmp"
    )

    chunks.to_json(
        temporary_jsonl,
        orient="records",
        lines=True,
        force_ascii=False
    )

    temporary_jsonl.replace(jsonl_path)

    logger.info(
        "Document inventory saved: %s",
        inventory_path
    )

    logger.info(
        "Parquet corpus saved: %s",
        parquet_path
    )

    logger.info(
        "JSONL corpus saved: %s",
        jsonl_path
    )


# ==========================================
# GENERATE CORPUS STATISTICS
# ==========================================

def generate_statistics(
    documents: pd.DataFrame,
    chunks: pd.DataFrame,
    elapsed_seconds: float
) -> dict:

    statistics = {

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "total_companies": int(
            documents["ticker"].nunique()
        ),

        "total_documents": int(
            len(documents)
        ),

        "total_chunks": int(
            len(chunks)
        ),

        "total_chunk_tokens": int(
            chunks["token_count"].sum()
        ),

        "average_chunk_tokens": round(
            float(chunks["token_count"].mean()),
            2
        ),

        "minimum_chunk_tokens": int(
            chunks["token_count"].min()
        ),

        "maximum_chunk_tokens": int(
            chunks["token_count"].max()
        ),

        "documents_by_company": (
            documents["ticker"]
            .value_counts()
            .to_dict()
        ),

        "chunks_by_company": (
            chunks["ticker"]
            .value_counts()
            .to_dict()
        ),

        "chunks_by_section": (
            chunks["section_name"]
            .value_counts()
            .to_dict()
        ),

        "documents_by_form": (
            documents["form"]
            .value_counts()
            .to_dict()
        ),

        "processing_time_seconds": round(
            elapsed_seconds,
            2
        ),
    }

    return statistics


# ==========================================
# MAIN CORPUS BUILDING PIPELINE
# ==========================================

def build_corpus():

    start_time = time.perf_counter()

    logger.info(
        "Starting FinResearch AI corpus pipeline"
    )

    metadata_records = load_filing_metadata()

    logger.info(
        "Total unique filings: %s",
        len(metadata_records)
    )

    document_records = []

    all_chunks = []

    failures = []

    for metadata in tqdm(
        metadata_records,
        desc="Processing SEC filings",
        unit="filing"
    ):

        try:

            document_record, chunk_records = (
                process_filing(metadata)
            )

            document_records.append(
                document_record
            )

            all_chunks.extend(
                chunk_records
            )

        except Exception as error:

            logger.exception(
                "Failed processing %s | %s",
                metadata.get("ticker"),
                metadata.get("accession")
            )

            failures.append({

                "ticker": metadata.get("ticker"),

                "accession": metadata.get(
                    "accession"
                ),

                "error": str(error),
            })

    # Record failures for debugging.

    failure_path = (
        CHUNKS_DIR / "failures.json"
    )

    write_json_atomic(
        failures,
        failure_path
    )

    # Do not publish an incomplete corpus.

    if failures:

        raise RuntimeError(
            f"{len(failures)} filings failed. "
            f"Review {failure_path}"
        )

    documents = pd.DataFrame(
        document_records
    )

    chunks = pd.DataFrame(
        all_chunks
    )

    # Ensure deterministic output ordering.

    documents = documents.sort_values(

        ["ticker", "filing_date", "accession"]

    ).reset_index(drop=True)

    chunks = chunks.sort_values(

        [
            "ticker",
            "filing_date",
            "accession",
            "section_index",
            "chunk_index"
        ]

    ).reset_index(drop=True)

    validate_corpus(
        documents,
        chunks
    )

    save_corpus(
        documents,
        chunks
    )

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    statistics = generate_statistics(
        documents,
        chunks,
        elapsed_seconds
    )

    write_json_atomic(

        statistics,

        CHUNKS_DIR / "corpus_statistics.json"
    )

    print("\n" + "=" * 65)

    print(
        "FINRESEARCH AI - CORPUS BUILD COMPLETE"
    )

    print("=" * 65)

    print(
        json.dumps(
            statistics,
            indent=2
        )
    )

    logger.info(
        "Corpus pipeline completed successfully"
    )


if __name__ == "__main__":

    build_corpus()