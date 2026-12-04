import time

from verification.schemas import VerificationStatus

from verification.evidence_windows import (
    FinancialEvidenceWindowExtractor,
)

from verification.window_schemas import (
    WindowPrediction,
    WindowVerificationResult,
)


class FinancialWindowVerifier:

    def __init__(
        self,
        engine,
        extractor=None,
        entailment_threshold=0.8,
        contradiction_threshold=0.8,
        max_windows=32,
    ):

        if not 0.5 < entailment_threshold <= 1:
            raise ValueError("Invalid entailment threshold")

        if not 0.5 < contradiction_threshold <= 1:
            raise ValueError("Invalid contradiction threshold")

        if max_windows < 1:
            raise ValueError("Invalid maximum window count")

        self.engine = engine

        self.extractor = (
            extractor
            if extractor is not None
            else FinancialEvidenceWindowExtractor(
                window_size=3,
                stride=1,
            )
        )

        self.entailment_threshold = entailment_threshold

        self.contradiction_threshold = contradiction_threshold

        self.max_windows = max_windows

    def verify(self, claim, evidence_id, evidence_text):

        if not claim.strip():
            raise ValueError("Empty claim")

        if not evidence_text.strip():
            raise ValueError("Empty evidence")

        started = time.perf_counter()

        all_windows = self.extractor.extract(
            evidence_text,
            evidence_id,
        )

        windows = all_windows[:self.max_windows]

        incomplete = len(all_windows) > len(windows)

        pairs = [(evidence_text, claim)]

        pairs.extend(
            (window.text, claim)
            for window in windows
        )

        predictions = self.engine.predict(pairs)

        if len(predictions) != len(pairs):
            raise RuntimeError("NLI prediction count mismatch")

        full = predictions[0]

        results = []

        for window, prediction in zip(
            windows,
            predictions[1:],
            strict=True,
        ):

            results.append(
                WindowPrediction(
                    window_id=window.window_id,
                    evidence_id=window.evidence_id,
                    text=window.text,
                    start=window.start,
                    end=window.end,
                    prediction=prediction,
                )
            )

        valid = [
            result
            for result in results
            if not result.prediction.truncated
        ]

        best = max(
            valid,
            key=lambda result: result.prediction.entailment,
            default=None,
        )

        usable_predictions = [
            result.prediction
            for result in valid
        ]

        if not full.truncated:

            usable_predictions.append(full)

        supporting = any(
            prediction.entailment >= self.entailment_threshold
            for prediction in usable_predictions
        )

        contradicting = any(
            prediction.contradiction >= self.contradiction_threshold
            for prediction in usable_predictions
        )

        if supporting and contradicting:

            status = VerificationStatus.CONFLICTING

        elif contradicting:

            status = VerificationStatus.CONTRADICTED

        elif incomplete or full.truncated or any(
            result.prediction.truncated
            for result in results
        ):

            status = VerificationStatus.UNCERTAIN

        elif supporting:

            status = VerificationStatus.SUPPORTED

        elif usable_predictions and all(
            prediction.neutral >= 0.8
            for prediction in usable_predictions
        ):

            status = VerificationStatus.UNSUPPORTED

        else:

            status = VerificationStatus.UNCERTAIN

        improvement = (
            best.prediction.entailment - full.entailment
            if best is not None and not full.truncated
            else 0.0
        )

        return WindowVerificationResult(
            claim=claim,
            evidence_id=evidence_id,
            full_passage_prediction=full,
            window_predictions=results,
            best_window=best,
            status=status,
            entailment_improvement=improvement,
            total_windows=len(results),
            truncated_windows=sum(
                result.prediction.truncated
                for result in results
            ),
            latency_ms=(
                time.perf_counter() - started
            ) * 1000,
        )
