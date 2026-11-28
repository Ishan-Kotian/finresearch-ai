
import logging

from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from config.settings import (
    EMBEDDING_DIMENSION,
    TOP_K_RESULTS,
)


logger = logging.getLogger(__name__)


class FinancialVectorStore:

    def __init__(
        self,
        dimension: int = EMBEDDING_DIMENSION
    ):

        if dimension <= 0:
            raise ValueError(
                "Dimension must be positive"
            )

        self.dimension = dimension

        self.index = faiss.IndexFlatIP(
            dimension
        )

        self.metadata = pd.DataFrame()

    # ======================================
    # VALIDATE VECTORS
    # ======================================

    def validate_vectors(
        self,
        vectors: np.ndarray
    ) -> np.ndarray:

        vectors = np.ascontiguousarray(
            vectors,
            dtype=np.float32
        )

        if vectors.ndim != 2:

            raise ValueError(
                "Vectors must be a 2D matrix"
            )

        if vectors.shape[1] != self.dimension:

            raise ValueError(
                f"Expected dimension "
                f"{self.dimension}, received "
                f"{vectors.shape[1]}"
            )

        if len(vectors) == 0:

            raise ValueError(
                "No vectors provided"
            )

        if not np.isfinite(vectors).all():

            raise ValueError(
                "Vectors contain invalid values"
            )

        norms = np.linalg.norm(
            vectors,
            axis=1
        )

        if not np.allclose(
            norms,
            1.0,
            atol=1e-4
        ):

            raise ValueError(
                "Vectors must be L2 normalized"
            )

        return vectors

    # ======================================
    # BUILD FAISS INDEX
    # ======================================

    def build(
        self,
        embeddings: np.ndarray,
        metadata: pd.DataFrame
    ):

        embeddings = self.validate_vectors(
            embeddings
        )

        if len(embeddings) != len(metadata):

            raise ValueError(
                "Embedding and metadata counts "
                "do not match"
            )

        if "chunk_id" not in metadata.columns:

            raise ValueError(
                "Metadata requires chunk_id"
            )

        if metadata["chunk_id"].isna().any():

            raise ValueError(
                "Missing chunk IDs"
            )

        if not metadata["chunk_id"].is_unique:

            raise ValueError(
                "Duplicate chunk IDs"
            )

        self.index = faiss.IndexFlatIP(
            self.dimension
        )

        self.index.add(embeddings)

        self.metadata = (
            metadata.copy()
            .reset_index(drop=True)
        )

        self.metadata["vector_id"] = np.arange(
            len(self.metadata),
            dtype=np.int64
        )

        logger.info(
            "FAISS index built with %s vectors",
            self.index.ntotal
        )

    # ======================================
    # SEMANTIC VECTOR SEARCH
    # ======================================

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = TOP_K_RESULTS
    ) -> pd.DataFrame:

        if self.index.ntotal == 0:

            raise ValueError(
                "FAISS index is empty"
            )

        if top_k <= 0:

            raise ValueError(
                "top_k must be positive"
            )

        query_vector = np.asarray(
            query_vector,
            dtype=np.float32
        )

        if query_vector.ndim == 1:

            query_vector = query_vector.reshape(
                1, -1
            )

        query_vector = self.validate_vectors(
            query_vector
        )

        if len(query_vector) != 1:

            raise ValueError(
                "Search expects one query vector"
            )

        top_k = min(
            top_k,
            self.index.ntotal
        )

        scores, indices = self.index.search(
            query_vector,
            top_k
        )

        valid = indices[0] >= 0

        vector_ids = indices[0][valid]

        similarity_scores = scores[0][valid]

        results = self.metadata.iloc[
            vector_ids
        ].copy()

        results["similarity_score"] = (
            similarity_scores
        )

        results["rank"] = np.arange(
            1,
            len(results) + 1
        )

        return results.reset_index(drop=True)

    # ======================================
    # SAVE VECTOR INDEX
    # ======================================

    def save(
        self,
        index_path: Path,
        metadata_path: Path
    ):

        if self.index.ntotal == 0:

            raise ValueError(
                "Cannot save an empty index"
            )

        index_path = Path(index_path)

        metadata_path = Path(metadata_path)

        index_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        metadata_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_index = index_path.with_suffix(
            ".faiss.tmp"
        )

        temporary_metadata = (
            metadata_path.with_suffix(
                ".parquet.tmp"
            )
        )

        faiss.write_index(
            self.index,
            str(temporary_index)
        )

        self.metadata.to_parquet(
            temporary_metadata,
            index=False,
            engine="pyarrow",
            coerce_timestamps="us",
            allow_truncated_timestamps=True
        )

        temporary_index.replace(index_path)

        temporary_metadata.replace(metadata_path)

        logger.info(
            "FAISS index saved: %s",
            index_path
        )

        logger.info(
            "Vector metadata saved: %s",
            metadata_path
        )

    # ======================================
    # LOAD EXISTING VECTOR INDEX
    # ======================================

    @classmethod
    def load(
        cls,
        index_path: Path,
        metadata_path: Path
    ):

        index_path = Path(index_path)

        metadata_path = Path(metadata_path)

        if not index_path.exists():

            raise FileNotFoundError(index_path)

        if not metadata_path.exists():

            raise FileNotFoundError(metadata_path)

        index = faiss.read_index(
            str(index_path)
        )

        metadata = pd.read_parquet(
            metadata_path
        )

        if index.metric_type != (
            faiss.METRIC_INNER_PRODUCT
        ):

            raise ValueError(
                "Unexpected index metric"
            )

        if index.ntotal != len(metadata):

            raise ValueError(
                "Index and metadata count mismatch"
            )

        if not np.array_equal(
            metadata["vector_id"].to_numpy(),
            np.arange(index.ntotal)
        ):

            raise ValueError(
                "Invalid metadata vector ordering"
            )

        if (
            metadata["chunk_id"].isna().any()
            or not metadata["chunk_id"].is_unique
        ):

            raise ValueError(
                "Invalid chunk IDs in metadata"
            )

        store = cls(
            dimension=index.d
        )

        store.index = index

        store.metadata = metadata

        logger.info(
            "Loaded FAISS index with %s vectors",
            index.ntotal
        )

        return store

    # ======================================
    # INDEX STATISTICS
    # ======================================

    def get_index_info(self) -> dict:

        return {

            "index_type": type(
                self.index
            ).__name__,

            "dimension": self.dimension,

            "total_vectors": int(
                self.index.ntotal
            ),

            "metadata_records": int(
                len(self.metadata)
            ),

            "metric": "inner_product",

            "normalized_vectors": True,

            "raw_vector_storage_mb": round(
                self.index.ntotal
                * self.dimension
                * 4
                / (1024 ** 2),
                2
            ),
        }
