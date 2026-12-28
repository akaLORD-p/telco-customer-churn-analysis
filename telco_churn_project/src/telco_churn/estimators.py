"""Scikit-learn-compatible estimator adapters for third-party learners.

CatBoost 1.2.x does not expose the new estimator tags required by recent
scikit-learn releases. This adapter supplies the sklearn classifier protocol
while delegating fitting and prediction to CatBoost itself.
"""
from __future__ import annotations

from sklearn.base import BaseEstimator, ClassifierMixin
from catboost import CatBoostClassifier


class CatBoostClassifierAdapter(ClassifierMixin, BaseEstimator):
    """Minimal cloneable sklearn classifier wrapper around CatBoostClassifier."""

    def __init__(
        self,
        iterations: int = 200,
        learning_rate: float = 0.05,
        depth: int = 4,
        l2_leaf_reg: float = 3.0,
        auto_class_weights: str | None = "Balanced",
        random_seed: int = 42,
        verbose: bool = False,
        thread_count: int = 1,
        allow_writing_files: bool = False,
    ) -> None:
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.auto_class_weights = auto_class_weights
        self.random_seed = random_seed
        self.verbose = verbose
        self.thread_count = thread_count
        self.allow_writing_files = allow_writing_files

    def fit(self, X, y, **fit_params):
        self.estimator_ = CatBoostClassifier(
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg,
            auto_class_weights=self.auto_class_weights,
            random_seed=self.random_seed,
            verbose=self.verbose,
            thread_count=self.thread_count,
            allow_writing_files=self.allow_writing_files,
        )
        self.estimator_.fit(X, y, **fit_params)
        self.classes_ = self.estimator_.classes_
        self.n_features_in_ = getattr(self.estimator_, "n_features_in_", X.shape[1])
        return self

    def predict(self, X):
        return self.estimator_.predict(X).reshape(-1)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def get_feature_importance(self):
        return self.estimator_.feature_importances_
