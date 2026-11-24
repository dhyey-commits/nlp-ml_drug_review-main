__all__ = [
    "TFIDFLogisticRegression",
    "Word2VecBiLSTM",
    "BERTClassifier",
    "BioBERTClassifier",
    "ClinicalBERTClassifier",
]


def __getattr__(name):
    if name in {"TFIDFLogisticRegression", "Word2VecBiLSTM"}:
        from .baseline_models import TFIDFLogisticRegression, Word2VecBiLSTM

        return {
            "TFIDFLogisticRegression": TFIDFLogisticRegression,
            "Word2VecBiLSTM": Word2VecBiLSTM,
        }[name]

    if name in {"BERTClassifier", "BioBERTClassifier", "ClinicalBERTClassifier"}:
        from .bert_model import BERTClassifier, BioBERTClassifier, ClinicalBERTClassifier

        return {
            "BERTClassifier": BERTClassifier,
            "BioBERTClassifier": BioBERTClassifier,
            "ClinicalBERTClassifier": ClinicalBERTClassifier,
        }[name]

    raise AttributeError(f"module 'models' has no attribute {name!r}")