
import hashlib
import json
import logging
import time

import pandas as pd

from tqdm import tqdm

from config.settings import (
    CORPUS_PATH,
    EMBEDDING_CORPUS_PATH,
    EMBEDDING_CORPUS_STATS_PATH,
    ADAPTIVE_CHUNK_SIZE,
    ADAPTIVE_CHUNK_OVERLAP,
)

from rag.embeddings import FinancialEmbeddingEngine
from rag.chunker import count_tokens


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ==========================================
# GENERATE CHILD CHUNK ID
# ==========================================

def generate_child_chunk_id(
    parent_chunk_id: str,
    child_index: int,
    text: str
) -> str:

    raw_id = (
        f"{parent_chunk_id}|"
        f"{child_index}|"
        f"{text}"
    )

    return hashlib.sha256(
        raw_id.encode("utf-8")
    ).hexdigest()


# ==========================================
# TOKENIZER-AWARE TEXT SPLITTING
# ==========================================

def split_model_text(
    text: str,
    tokenizer,
    chunk_size: int = ADAPTIVE_CHUNK_SIZE,
    overlap: int = ADAPTIVE_CHUNK_OVERLAP,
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

    if not tokenizer.is_fast:

        raise ValueError(
            "A fast tokenizer is required"
        )

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False,
    )

    offsets = encoded["offset_mapping"]

    if not offsets:

        return [text]

    chunks = []

    start = 0

    while start < len(offsets):

        end = min(
            start + chunk_size,
            len(offsets)
        )

        char_start = (
            0 if start == 0
            else offsets[start][0]
        )

        char_end = (
            len(text)
            if end == len(offsets)
            else offsets[end - 1][1]
        )

        chunk_text = text[
            char_start:char_end
        ].strip()

        if chunk_text:

            chunks.append(chunk_text)

        if end == len(offsets):

            break

        start = end - overlap

    return chunks


# ==========================================
# PROCESS INDIVIDUAL CHUNK
# ==========================================

def adapt_chunk(
    record: dict,
    engine: FinancialEmbeddingEngine
) -> list[dict]:

    original_text = record["text"]

    original_chunk_id = record["chunk_id"]

    model_token_count = (
        engine.count_model_tokens(
            original_text
        )
    )

    max_length = engine.model.max_seq_length

    # Preserve compatible chunks unchanged.

    if model_token_count <= max_length:

        output = record.copy()

        output["parent_chunk_id"] = (
            original_chunk_id
        )

        output["model_token_count"] = (
            model_token_count
        )

        output["was_split"] = False

        output["child_index"] = 0

        return [output]

    # Split oversized chunks.

    logger.info(
        "Splitting %s | %s | %s tokens",
        record["ticker"],
        record["section_name"],
        model_token_count
    )

    child_texts = split_model_text(
        original_text,
        engine.tokenizer,
    )

    if not child_texts:

        raise ValueError(
            "No child chunks generated"
        )

    results = []

    for child_index, child_text in enumerate(
        child_texts
    ):

        child_token_count = (
            engine.count_model_tokens(
                child_text
            )
        )

        if child_token_count > max_length:

            raise ValueError(
                "Child chunk exceeds model limit: "
                f"{child_token_count}"
            )

        child_record = record.copy()

        child_record["chunk_id"] = (
            generate_child_chunk_id(
                original_chunk_id,
                child_index,
                child_text
            )
        )

        child_record["parent_chunk_id"] = (
            original_chunk_id
        )

        child_record["text"] = child_text

        child_record["token_count"] = (
            count_tokens(child_text)
        )

        child_record["model_token_count"] = (
            child_token_count
        )

        child_record["was_split"] = True

        child_record["child_index"] = (
            child_index
        )

        results.append(child_record)

    return results


# ==========================================
# VALIDATE EMBEDDING CORPUS
# ==========================================

def validate_embedding_corpus(
    original: pd.DataFrame,
    adapted: pd.DataFrame,
    max_length: int
):

    if adapted.empty:

        raise ValueError(
            "Embedding corpus is empty"
        )

    if not adapted["chunk_id"].is_unique:

        raise ValueError(
            "Duplicate chunk IDs detected"
        )

    if adapted["text"].isna().any():

        raise ValueError(
            "Missing chunk text"
        )

    if adapted["text"].str.strip().eq("").any():

        raise ValueError(
            "Empty chunk text detected"
        )

    if (
        adapted["model_token_count"] > max_length
    ).any():

        raise ValueError(
            "Oversized chunks remain"
        )

    if (
        adapted["model_token_count"] <= 0
    ).any():

        raise ValueError(
            "Invalid model token counts"
        )

    if set(original["chunk_id"]) != set(
        adapted["parent_chunk_id"]
    ):

        raise ValueError(
            "Original chunk coverage was lost"
        )

    if set(original["document_id"]) != set(
        adapted["document_id"]
    ):

        raise ValueError(
            "Document coverage was lost"
        )

    if adapted["source_url"].isna().any():

        raise ValueError(
            "Missing SEC citations"
        )

    logger.info(
        "All embedding corpus quality checks passed"
    )


# ==========================================
# BUILD MODEL-COMPATIBLE CORPUS
# ==========================================

def build_embedding_corpus():

    start_time = time.perf_counter()

    logger.info(
        "Loading original financial corpus"
    )

    original = pd.read_parquet(
        CORPUS_PATH
    )

    engine = FinancialEmbeddingEngine()

    logger.info(
        "Original chunks: %s",
        len(original)
    )

    adapted_records = []

    for record in tqdm(
        original.to_dict("records"),
        desc="Adapting financial chunks",
        unit="chunk"
    ):

        results = adapt_chunk(
            record,
            engine
        )

        adapted_records.extend(results)

    adapted = pd.DataFrame(
        adapted_records
    )

    validate_embedding_corpus(
        original,
        adapted,
        engine.model.max_seq_length
    )

    # Save the new corpus without modifying
    # the original financial corpus.

    temporary_path = (
        EMBEDDING_CORPUS_PATH.with_suffix(
            ".parquet.tmp"
        )
    )

    adapted.to_parquet(
        temporary_path,
        index=False,
        engine="pyarrow",
        coerce_timestamps="us",
        allow_truncated_timestamps=True,
    )

    temporary_path.replace(
        EMBEDDING_CORPUS_PATH
    )

    split_parents = adapted.loc[
        adapted["was_split"],
        "parent_chunk_id"
    ].nunique()

    statistics = {

        "embedding_model": engine.model_name,

        "original_chunks": int(
            len(original)
        ),

        "adapted_chunks": int(
            len(adapted)
        ),

        "oversized_original_chunks": int(
            split_parents
        ),

        "unchanged_chunks": int(
            (~adapted["was_split"]).sum()
        ),

        "generated_child_chunks": int(
            adapted["was_split"].sum()
        ),

        "additional_chunks": int(
            len(adapted) - len(original)
        ),

        "maximum_model_tokens": int(
            adapted["model_token_count"].max()
        ),

        "minimum_model_tokens": int(
            adapted["model_token_count"].min()
        ),

        "average_model_tokens": round(
            float(
                adapted["model_token_count"].mean()
            ),
            2
        ),

        "remaining_oversized_chunks": int(
            (
                adapted["model_token_count"]
                > engine.model.max_seq_length
            ).sum()
        ),

        "total_documents": int(
            adapted["document_id"].nunique()
        ),

        "processing_time_seconds": round(
            time.perf_counter() - start_time,
            2
        ),
    }

    with EMBEDDING_CORPUS_STATS_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            statistics,
            file,
            indent=2
        )

    print("\n" + "=" * 65)

    print(
        "FINRESEARCH AI - EMBEDDING CORPUS READY"
    )

    print("=" * 65)

    print(
        json.dumps(
            statistics,
            indent=2
        )
    )

    logger.info(
        "Embedding corpus saved: %s",
        EMBEDDING_CORPUS_PATH
    )


if __name__ == "__main__":

    build_embedding_corpus()
