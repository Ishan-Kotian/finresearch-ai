
import math

from numbers import Integral
from collections.abc import Mapping, Sequence

from pydantic import BaseModel

from config.settings import (
    EVALUATION_RELEVANCE_THRESHOLD,
)


# ==========================================
# METRIC RESPONSE SCHEMA
# ==========================================

class RetrievalMetrics(BaseModel):

    k: int

    retrieved_count: int
    relevant_retrieved: int
    total_relevant: int

    judged_retrieved: int
    judgment_coverage: float

    precision: float
    recall: float
    hit_rate: float
    reciprocal_rank: float
    average_precision: float
    ndcg: float


# ==========================================
# INPUT VALIDATION
# ==========================================

def validate_inputs(
    ranked_ids,
    relevance,
    k,
    threshold,
):

    if (
        not isinstance(k, Integral)
        or isinstance(k, bool)
        or k <= 0
    ):
        raise ValueError(
            "k must be a positive integer"
        )

    if threshold not in [1, 2, 3]:
        raise ValueError(
            "Invalid relevance threshold"
        )

    if isinstance(ranked_ids, str):
        raise ValueError(
            "ranked_ids must be a sequence of IDs"
        )

    if len(ranked_ids) != len(set(ranked_ids)):
        raise ValueError(
            "Duplicate retrieved chunk IDs"
        )

    for chunk_id, grade in relevance.items():

        if (
            not isinstance(grade, Integral)
            or isinstance(grade, bool)
            or grade not in [0, 1, 2, 3]
        ):
            raise ValueError(
                f"Invalid relevance grade: "
                f"{chunk_id} = {grade}"
            )


# ==========================================
# BINARY RELEVANCE
# ==========================================

def is_relevant(
    chunk_id,
    relevance,
    threshold=EVALUATION_RELEVANCE_THRESHOLD,
):

    return int(
        relevance.get(chunk_id, 0)
        >= threshold
    )


# ==========================================
# PRECISION@K
# ==========================================

def precision_at_k(
    ranked_ids,
    relevance,
    k,
    threshold=EVALUATION_RELEVANCE_THRESHOLD,
):

    validate_inputs(
        ranked_ids, relevance, k, threshold
    )

    hits = sum(
        is_relevant(
            chunk_id,
            relevance,
            threshold,
        )
        for chunk_id in ranked_ids[:k]
    )

    return hits / k


# ==========================================
# RECALL@K
# ==========================================

def recall_at_k(
    ranked_ids,
    relevance,
    k,
    threshold=EVALUATION_RELEVANCE_THRESHOLD,
):

    validate_inputs(
        ranked_ids, relevance, k, threshold
    )

    total_relevant = sum(
        grade >= threshold
        for grade in relevance.values()
    )

    if total_relevant == 0:
        return 0.0

    hits = sum(
        is_relevant(
            chunk_id,
            relevance,
            threshold,
        )
        for chunk_id in ranked_ids[:k]
    )

    return hits / total_relevant


# ==========================================
# HIT RATE@K
# ==========================================

def hit_rate_at_k(
    ranked_ids,
    relevance,
    k,
    threshold=EVALUATION_RELEVANCE_THRESHOLD,
):

    validate_inputs(
        ranked_ids, relevance, k, threshold
    )

    return float(
        any(
            is_relevant(
                chunk_id,
                relevance,
                threshold,
            )
            for chunk_id in ranked_ids[:k]
        )
    )


# ==========================================
# RECIPROCAL RANK@K
# ==========================================

def reciprocal_rank_at_k(
    ranked_ids,
    relevance,
    k,
    threshold=EVALUATION_RELEVANCE_THRESHOLD,
):

    validate_inputs(
        ranked_ids, relevance, k, threshold
    )

    for rank, chunk_id in enumerate(
        ranked_ids[:k],
        start=1,
    ):

        if is_relevant(
            chunk_id,
            relevance,
            threshold,
        ):

            return 1.0 / rank

    return 0.0


# ==========================================
# AVERAGE PRECISION@K
# ==========================================

def average_precision_at_k(
    ranked_ids,
    relevance,
    k,
    threshold=EVALUATION_RELEVANCE_THRESHOLD,
):

    validate_inputs(
        ranked_ids, relevance, k, threshold
    )

    total_relevant = sum(
        grade >= threshold
        for grade in relevance.values()
    )

    denominator = min(
        total_relevant,
        k,
    )

    if denominator == 0:
        return 0.0

    hits = 0
    precision_sum = 0.0

    for rank, chunk_id in enumerate(
        ranked_ids[:k],
        start=1,
    ):

        if is_relevant(
            chunk_id,
            relevance,
            threshold,
        ):

            hits += 1

            precision_sum += (
                hits / rank
            )

    return precision_sum / denominator


# ==========================================
# DISCOUNTED CUMULATIVE GAIN
# ==========================================

def dcg(grades):

    return sum(
        (2 ** int(grade) - 1)
        / math.log2(rank + 1)

        for rank, grade in enumerate(
            grades,
            start=1,
        )
    )


# ==========================================
# NORMALIZED DCG@K
# ==========================================

def ndcg_at_k(
    ranked_ids,
    relevance,
    k,
):

    validate_inputs(
        ranked_ids,
        relevance,
        k,
        threshold=2,
    )

    retrieved_grades = [

        relevance.get(chunk_id, 0)

        for chunk_id in ranked_ids[:k]
    ]

    ideal_grades = sorted(
        relevance.values(),
        reverse=True,
    )[:k]

    actual_dcg = dcg(
        retrieved_grades
    )

    ideal_dcg = dcg(
        ideal_grades
    )

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg


# ==========================================
# JUDGMENT COVERAGE
# ==========================================

def judgment_coverage_at_k(
    ranked_ids,
    relevance,
    k,
):

    validate_inputs(
        ranked_ids,
        relevance,
        k,
        threshold=2,
    )

    retrieved = ranked_ids[:k]

    if not retrieved:
        return 0.0

    judged = sum(
        chunk_id in relevance
        for chunk_id in retrieved
    )

    return judged / len(retrieved)


# ==========================================
# UNIFIED QUERY EVALUATION
# ==========================================

def evaluate_query(
    ranked_ids: Sequence[str],
    relevance: Mapping[str, int],
    k: int = 5,
    threshold: int = (
        EVALUATION_RELEVANCE_THRESHOLD
    ),
    require_complete_judgments: bool = True,
) -> RetrievalMetrics:

    validate_inputs(
        ranked_ids,
        relevance,
        k,
        threshold,
    )

    retrieved = ranked_ids[:k]

    judged_count = sum(
        chunk_id in relevance
        for chunk_id in retrieved
    )

    if (
        require_complete_judgments
        and judged_count != len(retrieved)
    ):

        raise ValueError(
            "Unjudged retrieved passages detected"
        )

    relevant_retrieved = sum(
        is_relevant(
            chunk_id,
            relevance,
            threshold,
        )
        for chunk_id in retrieved
    )

    total_relevant = sum(
        grade >= threshold
        for grade in relevance.values()
    )

    return RetrievalMetrics(

        k=k,

        retrieved_count=len(retrieved),

        relevant_retrieved=relevant_retrieved,

        total_relevant=total_relevant,

        judged_retrieved=judged_count,

        judgment_coverage=judgment_coverage_at_k(
            ranked_ids, relevance, k
        ),

        precision=precision_at_k(
            ranked_ids, relevance, k, threshold
        ),

        recall=recall_at_k(
            ranked_ids, relevance, k, threshold
        ),

        hit_rate=hit_rate_at_k(
            ranked_ids, relevance, k, threshold
        ),

        reciprocal_rank=reciprocal_rank_at_k(
            ranked_ids, relevance, k, threshold
        ),

        average_precision=average_precision_at_k(
            ranked_ids, relevance, k, threshold
        ),

        ndcg=ndcg_at_k(
            ranked_ids, relevance, k
        ),
    )


# ==========================================
# MACRO-AVERAGED EVALUATION
# ==========================================

def aggregate_metrics(results):

    results = list(results)

    if not results:
        raise ValueError(
            "No query metrics to aggregate"
        )

    cutoffs = {
        result.k
        for result in results
    }

    if len(cutoffs) != 1:
        raise ValueError(
            "Cannot aggregate different cutoffs"
        )

    count = len(results)

    fields = {

        "precision": "precision",
        "recall": "recall",
        "hit_rate": "hit_rate",
        "mrr": "reciprocal_rank",
        "map": "average_precision",
        "ndcg": "ndcg",
        "judgment_coverage": "judgment_coverage",
    }

    report = {

        "k": results[0].k,

        "total_queries": count,

        "queries_without_relevant_evidence": sum(
            result.total_relevant == 0
            for result in results
        ),
    }

    for output_name, field_name in fields.items():

        report[output_name] = (
            sum(
                getattr(result, field_name)
                for result in results
            )
            / count
        )

    return report
