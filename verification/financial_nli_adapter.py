from verification.financial_normalizer import (
    normalize_financial_text,
)


class FinancialNLIAdapter:

    def __init__(self, engine):

        self.engine = engine
        self.model_name = engine.model_name

    def predict(self, pairs):

        normalized_pairs = [
            (
                normalize_financial_text(premise),
                normalize_financial_text(hypothesis),
            )
            for premise, hypothesis in pairs
        ]

        return self.engine.predict(
            normalized_pairs
        )

    def get_model_info(self):

        info = dict(
            self.engine.get_model_info()
        )

        info["financial_normalization"] = True
        info["adapter_version"] = "1.0.0"

        return info
