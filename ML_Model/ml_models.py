"""
models/ml_models.py
====================
Traditional ML classifiers for the ML subject benchmark.
All models use TF-IDF features and expose the same interface:
    model.fit(X_train, y_train)
    model.predict(X)
    model.evaluate(X_test, y_test) -> dict
    model.save(path)
    model.load(path)

Models:
    1. Logistic Regression  (TFIDFLogisticRegression — imported from baseline_models)
    2. Decision Tree        (DecisionTreeModel)
    3. Random Forest        (RandomForestModel)
    4. SVM                  (SVMModel)
"""

import os
import joblib
import numpy as np
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV


# ══════════════════════════════════════════════════════════════════════════════
# Shared TF-IDF config (same across all models for fair comparison)
# ══════════════════════════════════════════════════════════════════════════════

def _tfidf():
    return TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# 1. Decision Tree
# ══════════════════════════════════════════════════════════════════════════════

class DecisionTreeModel:
    """
    Decision Tree Classifier on TF-IDF features.

    Strengths  : Simple, interpretable, fast to train, no scaling needed.
    Limitations: Prone to overfitting on high-dimensional text data.
                 Sensitive to small changes in data.
    """

    def __init__(self, max_depth=None, min_samples_split=2):
        self.label_encoder = LabelEncoder()
        self.pipeline = Pipeline([
            ("tfidf", _tfidf()),
            ("clf", DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                class_weight="balanced",
                random_state=42,
            )),
        ])

    def fit(self, X_train, y_train):
        y_enc = self.label_encoder.fit_transform(y_train)
        self.pipeline.fit(X_train, y_enc)
        return self

    def predict(self, X):
        y_enc = self.pipeline.predict(X)
        return self.label_encoder.inverse_transform(y_enc)

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)

    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        return {
            "accuracy":    accuracy_score(y_test, y_pred),
            "f1_macro":    f1_score(y_test, y_pred, average="macro"),
            "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
            "report":      classification_report(y_test, y_pred),
            "predictions": y_pred,
        }

    def save(self, path="saved/decision_tree/dt.pkl"):
        os.makedirs(Path(path).parent, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "le": self.label_encoder}, path)
        print(f"[Decision Tree] Saved -> {path}")

    @classmethod
    def load(cls, path="saved/decision_tree/dt.pkl"):
        obj = cls()
        data = joblib.load(path)
        obj.pipeline      = data["pipeline"]
        obj.label_encoder = data["le"]
        return obj


# ══════════════════════════════════════════════════════════════════════════════
# 2. Random Forest
# ══════════════════════════════════════════════════════════════════════════════

class RandomForestModel:
    """
    Random Forest Classifier on TF-IDF features.

    Strengths  : Ensemble method — reduces overfitting vs single Decision Tree.
                 Handles class imbalance well with class_weight='balanced'.
                 Provides feature importance scores.
    Limitations: Slower to train than single tree.
                 Less interpretable than Decision Tree.
    """

    def __init__(self, n_estimators=100, max_depth=None):
        self.label_encoder = LabelEncoder()
        self.pipeline = Pipeline([
            ("tfidf", _tfidf()),
            ("clf", RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                class_weight="balanced",
                random_state=42,
                n_jobs=1,
            )),
        ])

    def fit(self, X_train, y_train):
        y_enc = self.label_encoder.fit_transform(y_train)
        self.pipeline.fit(X_train, y_enc)
        return self

    def predict(self, X):
        y_enc = self.pipeline.predict(X)
        return self.label_encoder.inverse_transform(y_enc)

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)

    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        return {
            "accuracy":    accuracy_score(y_test, y_pred),
            "f1_macro":    f1_score(y_test, y_pred, average="macro"),
            "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
            "report":      classification_report(y_test, y_pred),
            "predictions": y_pred,
        }

    def save(self, path="saved/random_forest/rf.pkl"):
        os.makedirs(Path(path).parent, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "le": self.label_encoder}, path)
        print(f"[Random Forest] Saved -> {path}")

    @classmethod
    def load(cls, path="saved/random_forest/rf.pkl"):
        obj = cls()
        data = joblib.load(path)
        obj.pipeline      = data["pipeline"]
        obj.label_encoder = data["le"]
        return obj


# ══════════════════════════════════════════════════════════════════════════════
# 3. SVM (Support Vector Machine)
# ══════════════════════════════════════════════════════════════════════════════

class SVMModel:
    """
    Linear SVM Classifier on TF-IDF features.

    LinearSVC is extremely effective for high-dimensional sparse text data.
    Wrapped with CalibratedClassifierCV to enable predict_proba output.

    Strengths  : Excellent on high-dimensional text data.
                 Fast training with LinearSVC.
                 Strong generalisation, low overfitting.
    Limitations: Less interpretable than tree-based models.
                 Requires calibration for probability estimates.
    """

    def __init__(self, C=1.0, max_iter=2000):
        self.label_encoder = LabelEncoder()
        self.pipeline = Pipeline([
            ("tfidf", _tfidf()),
            ("clf", CalibratedClassifierCV(
                LinearSVC(
                    C=C,
                    max_iter=max_iter,
                    class_weight="balanced",
                ),
                cv=3,
            )),
        ])

    def fit(self, X_train, y_train):
        y_enc = self.label_encoder.fit_transform(y_train)
        self.pipeline.fit(X_train, y_enc)
        return self

    def predict(self, X):
        y_enc = self.pipeline.predict(X)
        return self.label_encoder.inverse_transform(y_enc)

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)

    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        return {
            "accuracy":    accuracy_score(y_test, y_pred),
            "f1_macro":    f1_score(y_test, y_pred, average="macro"),
            "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
            "report":      classification_report(y_test, y_pred),
            "predictions": y_pred,
        }

    def save(self, path="saved/svm/svm.pkl"):
        os.makedirs(Path(path).parent, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "le": self.label_encoder}, path)
        print(f"[SVM] Saved -> {path}")

    @classmethod
    def load(cls, path="saved/svm/svm.pkl"):
        obj = cls()
        data = joblib.load(path)
        obj.pipeline      = data["pipeline"]
        obj.label_encoder = data["le"]
        return obj