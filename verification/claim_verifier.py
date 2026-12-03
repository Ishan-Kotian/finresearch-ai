import time

from collections import Counter

from config.settings import (
    NLI_ENTAILMENT_THRESHOLD,
    NLI_CONTRADICTION_THRESHOLD,
    NLI_VERIFICATION_VERSION,
)

from verification.schemas import (
    VerificationStatus,
    EvidenceVerification,
    ClaimVerification,
    VerificationReport,
)


def classify_claim(
    evidence_results,
    entailment_threshold=NLI_ENTAILMENT_THRESHOLD,
    contradiction_threshold=NLI_CONTRADICTION_THRESHOLD,
):

    supporting = []

    contradicting = []

    uncertain = False

    for result in evidence_results:

        prediction = result.prediction

        if prediction.truncated:

            uncertain = True

            continue

        if (
            prediction.entailment
            >= entailment_threshold
        ):

            supporting.append(
                result.evidence_id
            )

        elif (
            prediction.contradiction
            >= contradiction_threshold
        ):

            contradicting.append(
                result.evidence_id
            )

        elif prediction.neutral < 0.80:

            uncertain = True

    if supporting and contradicting:

        status = VerificationStatus.CONFLICTING

    elif contradicting:

        status = VerificationStatus.CONTRADICTED

    elif supporting and not uncertain:

        status = VerificationStatus.SUPPORTED

    elif uncertain:

        status = VerificationStatus.UNCERTAIN

    else:

        status = VerificationStatus.UNSUPPORTED

    return status, supporting, contradicting


class FinancialClaimVerifier:

    def __init__(self, engine):

        self.engine = engine

    def verify(self, claims, evidence_registry):

        started = time.perf_counter()

        claims = list(claims)

        pairs = []

        pair_metadata = []

        for claim_index, claim in enumerate(
            claims
        ):

            if not claim.claim.strip():

                raise ValueError(
                    "Claim cannot be empty"
                )

            if not claim.evidence_ids:

                raise ValueError(
                    "Claim must contain citations"
                )

            for evidence_id in dict.fromkeys(
                claim.evidence_ids
            ):

                if evidence_id not in evidence_registry:

                    raise ValueError(
                        f"Unknown citation: {evidence_id}"
                    )

                evidence = evidence_registry[
                    evidence_id
                ]

                text = (
                    evidence
                    if isinstance(evidence, str)
                    else evidence.text
                )

                pairs.append(
                    (text, claim.claim)
                )

                pair_metadata.append(
                    (claim_index, evidence_id)
                )

        predictions = self.engine.predict(
            pairs
        )

        if len(predictions) != len(pairs):

            raise RuntimeError(
                "NLI prediction count mismatch"
            )

        grouped = {
            index: []
            for index in range(len(claims))
        }

        for metadata, prediction in zip(
            pair_metadata,
            predictions,
        ):

            claim_index, evidence_id = metadata

            grouped[claim_index].append(
                EvidenceVerification(
                    evidence_id=evidence_id,
                    prediction=prediction,
                )
            )

        results = []

        for index, claim in enumerate(claims):

            evidence_results = grouped[index]

            status, supporting, contradicting = (
                classify_claim(
                    evidence_results
                )
            )

            results.append(
                ClaimVerification(
                    claim=claim.claim,
                    evidence_ids=claim.evidence_ids,
                    status=status,
                    supporting_evidence_ids=supporting,
                    contradicting_evidence_ids=contradicting,
                    evidence_results=evidence_results,
                )
            )

        counts = Counter(
            result.status.value
            for result in results
        )

        total = len(results)

        return VerificationReport(

            total_claims=total,

            supported_claims=counts["supported"],

            unsupported_claims=counts["unsupported"],

            contradicted_claims=counts["contradicted"],

            uncertain_claims=counts["uncertain"],

            conflicting_claims=counts["conflicting"],

            support_rate=(
                counts["supported"] / total
                if total else 0.0
            ),

            total_evidence_pairs=len(pairs),

            truncated_pairs=sum(
                prediction.truncated
                for prediction in predictions
            ),

            latency_ms=(
                time.perf_counter() - started
            ) * 1000,

            model_name=self.engine.model_name,

            version=NLI_VERIFICATION_VERSION,

            results=results,
        )
