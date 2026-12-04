"""XGBoost as a scikit-learn classifier that fits the team's pipelines.

Why a wrapper?
* XGBoost needs integer labels (0..7); our target is text ("N", "DI_HY", ...).
  The wrapper encodes labels in fit() and decodes them in predict().
* XGBoost has no class_weight argument. The wrapper turns class_weight="balanced"
  into balanced sample weights, so the "class_weight" imbalance strategy works the
  same way as for Decision Tree / SVM / Random Forest.
* Works for binary and multi-class targets.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight


class XGBoostClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, class_weight=None, n_estimators=300, learning_rate=0.1, max_depth=6,
                 min_child_weight=1, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                 tree_method="hist", n_jobs=-1, random_state=42):
        self.class_weight = class_weight
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.tree_method = tree_method
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("xgboost is not installed: run `pip install xgboost` in your .venv") from exc

        self.label_encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.label_encoder_.classes_
        y_enc = self.label_encoder_.transform(y)

        weights = None
        if self.class_weight == "balanced":
            weights = compute_sample_weight("balanced", y_enc)
        elif isinstance(self.class_weight, dict):
            weights = np.array([self.class_weight.get(c, 1.0) for c in np.asarray(y)], dtype=float)
        if sample_weight is not None:
            weights = np.asarray(sample_weight, dtype=float) * (1.0 if weights is None else weights)

        multi = len(self.classes_) > 2
        self.model_ = XGBClassifier(
            objective="multi:softprob" if multi else "binary:logistic",
            eval_metric="mlogloss" if multi else "logloss",
            n_estimators=self.n_estimators, learning_rate=self.learning_rate,
            max_depth=self.max_depth, min_child_weight=self.min_child_weight,
            subsample=self.subsample, colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda, tree_method=self.tree_method,
            n_jobs=self.n_jobs, random_state=self.random_state)
        self.model_.fit(X, y_enc, sample_weight=weights)
        self.n_features_in_ = self.model_.n_features_in_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_
