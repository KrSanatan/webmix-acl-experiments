"""Fold-local estimators and strict probability metrics; CPU only."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

from .folds import require_binary
from .io import ValidationError

XGB_PARAMS = {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.1,
              "subsample": 0.8, "colsample_bytree": 0.8, "n_jobs": 2,
              "random_state": 42, "seed": 42, "objective": "binary:logistic",
              "eval_metric": "logloss", "tree_method": "hist", "device": "cpu"}


def xgb_classifier():
    return XGBClassifier(**XGB_PARAMS)


def length_pipeline():
    return Pipeline([("scale", StandardScaler()),
                     ("logistic", LogisticRegression(random_state=42, max_iter=2000, solver="lbfgs"))])


def log_lengths(lengths):
    lengths = np.asarray(lengths, dtype=float)
    if lengths.ndim != 1 or not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValidationError("lengths must be finite positive values")
    return np.log(lengths).reshape(-1, 1)


class LengthResidualizer(TransformerMixin, BaseEstimator):
    """Input columns: log(word length), followed by features. Fit on training ONLY."""

    def fit(self, X, y=None):
        X = self._validate(X)
        self.regression_ = LinearRegression().fit(X[:, :1], X[:, 1:])
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "regression_")
        X = self._validate(X)
        if X.shape[1] != self.n_features_in_:
            raise ValidationError("residualizer feature schema changed")
        return X[:, 1:] - self.regression_.predict(X[:, :1])

    @staticmethod
    def _validate(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] < 2 or not len(X) or not np.isfinite(X).all():
            raise ValidationError("residualizer requires finite log-length + feature matrix")
        return X


def residual_pipeline():
    return Pipeline([("residualize", LengthResidualizer()), ("xgb", xgb_classifier())])


def validate_scores(y, scores, *, require_two_classes=True):
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    if y.ndim != 1 or scores.ndim != 1 or len(y) != len(scores) or not len(y):
        raise ValidationError("labels/scores must be nonempty, aligned 1D arrays")
    if not np.isin(y, [0, 1]).all():
        raise ValidationError("nonbinary labels")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValidationError("probability scores must be finite and in [0, 1]")
    if require_two_classes:
        require_binary(y, "AUROC")
    return y, scores


def auroc(y, scores):
    y, scores = validate_scores(y, scores)
    return float(roc_auc_score(y, scores))


def score_report(y, scores, *, allow_single_class=False):
    y, scores = validate_scores(y, scores, require_two_classes=not allow_single_class)
    counts = [int(np.sum(y == c)) for c in (0, 1)]
    result = {"n": len(y), "class_counts": counts}
    if min(counts) == 0:
        result.update({"auroc": None, "auroc_status": "undefined_single_class"})
    else:
        result.update({"auroc": auroc(y, scores), "auroc_status": "valid"})
    return result