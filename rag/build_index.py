
import hashlib
import json
import logging
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import faiss

from config.settings import (
    EMBEDDING_CORPUS_PATH,
    EMBEDDINGS_PATH,
    VECTOR_METADATA_PATH,
    FAISS_INDEX_PATH,
    INDEX_MANIFEST_PATH,
)

from rag.embeddings import FinancialEmbeddingEngine

from rag.vector_store import FinancialVectorStore


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ==========================================
# FILE FINGERPRINTING
# ==========================================

def calculate_file_hash(
    file_path: Path
) -> str:

    sha256 = hashlib.sha256()

    with Path(file_path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            sha256.update(block)

    return sha256.hexdigest()


# ==========================================
# SAVE EMBEDDING MATRIX
# ==========================================

def save_embeddings(
    embeddings: np.ndarray
):

    temporary_path = (
        EMBEDDINGS_PATH.with_suffix(
            ".npy.tmp"
        )
    )

    with temporary_path.open("wb") as file:

        np.save(
            file,
            embeddings,
            allow_pickle=False
        )

    temporary_path.replace(
        EMBEDDINGS_PATH
    )

    logger.info(
        "Embeddings saved: %s",
        EMBEDDINGS_PATH
    )


# ==========================================
# VALIDATE INPUT CORPUS
# ==========================================

def validate_corpus(
    chunks: pd.DataFrame
):

    if chunks.empty:

        raise ValueError(
            "Embedding corpus is empty"
        )

    required_columns = [

        "chunk_id",
        "document_id",
        "parent_chunk_id",
        "ticker",
        "form",
        "filing_date",
        "section_name",
        "source_url",
        "model_token_count",
        "text",
    ]

    missing_columns = [

        column
        for column in required_columns
        if column not in chunks.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if chunks[required_columns].isna().any().any():

        raise ValueError(
            "Missing required corpus values"
        )

    if not chunks["chunk_id"].is_unique:

        raise ValueError(
            "Duplicate chunk IDs"
        )

    if chunks["text"].str.strip().eq("").any():

        raise ValueError(
            "Empty text detected"
        )

    logger.info(
        "Input corpus validation passed"
    )


# ==========================================
# MAIN INDEX BUILD PIPELINE
# ==========================================

def build_index():

    pipeline_start = time.perf_counter()

    logger.info(
        "Starting FinResearch AI vector pipeline"
    )

    # STEP 1: Load model-compatible corpus.

    chunks = pd.read_parquet(
        EMBEDDING_CORPUS_PATH
    )

    chunks = chunks.reset_index(drop=True)

    validate_corpus(chunks)

    corpus_hash = calculate_file_hash(
        EMBEDDING_CORPUS_PATH
    )

    logger.info(
        "Total chunks: %s",
        len(chunks)
    )

    logger.info(
        "Total documents: %s",
        chunks["document_id"].nunique()
    )

    # STEP 2: Initialize embedding engine.

    engine = FinancialEmbeddingEngine()

    model_info = engine.get_model_info()

    # STEP 3: Generate financial embeddings.

    embedding_start = time.perf_counter()

    embeddings = engine.embed_documents(

        chunks["text"].tolist(),

        show_progress=True
    )

    embedding_time = (
        time.perf_counter()
        - embedding_start
    )

    logger.info(
        "Embedding matrix shape: %s",
        embeddings.shape
    )

    logger.info(
        "Embedding generation completed "
        "in %.2f seconds",
        embedding_time
    )

    # STEP 4: Build FAISS index.

    index_start = time.perf_counter()

    store = FinancialVectorStore(
        dimension=engine.dimension
    )

    store.build(
        embeddings,
        chunks
    )

    index_build_time = (
        time.perf_counter()
        - index_start
    )

    # STEP 5: Persist all vector artifacts.

    save_embeddings(embeddings)

    store.save(
        FAISS_INDEX_PATH,
        VECTOR_METADATA_PATH
    )

    # STEP 6: Reload and validate index.

    loaded_store = FinancialVectorStore.load(
        FAISS_INDEX_PATH,
        VECTOR_METADATA_PATH
    )

    loaded_embeddings = np.load(
        EMBEDDINGS_PATH,
        allow_pickle=False
    )

    assert loaded_store.index.ntotal == len(chunks)

    assert loaded_embeddings.shape == (
        len(chunks),
        engine.dimension
    )

    assert np.array_equal(
        embeddings,
        loaded_embeddings
    )

    assert loaded_store.metadata[
        "chunk_id"
    ].tolist() == chunks["chunk_id"].tolist()

    # Check that persisted FAISS vectors match
    # the original embedding matrix.

    reconstructed = (
        loaded_store.index.reconstruct_n(
            0,
            len(chunks)
        )
    )

    assert np.array_equal(
        reconstructed,
        embeddings
    )

    logger.info(
        "Persisted vector validation passed"
    )

    # STEP 7: Build index manifest.

    elapsed = (
        time.perf_counter()
        - pipeline_start
    )

    manifest = {

        "index_version": "1.0.0",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "corpus_sha256": corpus_hash,

        "model": model_info,

        "index": store.get_index_info(),

        "faiss_version": faiss.__version__,

        "total_companies": int(
            chunks["ticker"].nunique()
        ),

        "total_documents": int(
            chunks["document_id"].nunique()
        ),

        "total_chunks": int(
            len(chunks)
        ),

        "embedding_generation_seconds": round(
            embedding_time,
            2
        ),

        "index_build_seconds": round(
            index_build_time,
            4
        ),

        "total_pipeline_seconds": round(
            elapsed,
            2
        ),

        "embeddings_per_second": round(
            len(embeddings)
            / max(embedding_time, 1e-9),
            2
        ),

        "artifacts": {

            "embeddings": {

                "filename": EMBEDDINGS_PATH.name,

                "sha256": calculate_file_hash(
                    EMBEDDINGS_PATH
                ),

                "size_bytes": (
                    EMBEDDINGS_PATH.stat().st_size
                ),
            },

            "faiss_index": {

                "filename": FAISS_INDEX_PATH.name,

                "sha256": calculate_file_hash(
                    FAISS_INDEX_PATH
                ),

                "size_bytes": (
                    FAISS_INDEX_PATH.stat().st_size
                ),
            },

            "metadata": {

                "filename": VECTOR_METADATA_PATH.name,

                "sha256": calculate_file_hash(
                    VECTOR_METADATA_PATH
                ),

                "size_bytes": (
                    VECTOR_METADATA_PATH
                    .stat().st_size
                ),
            },
        },
    }

    temporary_manifest = (
        INDEX_MANIFEST_PATH.with_suffix(
            ".json.tmp"
        )
    )

    with temporary_manifest.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=2
        )

    temporary_manifest.replace(
        INDEX_MANIFEST_PATH
    )

    print("\n" + "=" * 65)

    print(
        "FINRESEARCH AI - VECTOR INDEX READY"
    )

    print("=" * 65)

    print(
        json.dumps(
            manifest,
            indent=2
        )
    )

    logger.info(
        "Vector pipeline completed successfully"
    )


if __name__ == "__main__":

    build_index()
