"""Model training and evaluation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, TARGET

SEED = 42


def candidate_models() -> dict[str, BaseEstimator]:
    """The two models compared by this tool."""
    return {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "gradient_boosting": GradientBoostingClassifier(random_state=SEED),
    }


def split(df: pd.DataFrame, test_size: float = 0.25, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified hold-out split (same churn rate in both parts)."""
    train, test = train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=seed)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 5) -> pd.DataFrame:
    """Predicted vs observed churn rate in equal-sized groups ordered by prediction."""
    order = np.argsort(p, kind="stable")
    rows = []
    for chunk in np.array_split(order, bins):
        rows.append({"customers": len(chunk), "mean_predicted": float(p[chunk].mean()),
                     "observed_rate": float(y[chunk].mean())})
    return pd.DataFrame(rows)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 5) -> float:
    """Size-weighted mean gap between predicted and observed rate over the groups."""
    t = calibration_table(y, p, bins)
    return float((t["customers"] * (t["mean_predicted"] - t["observed_rate"]).abs()).sum() / t["customers"].sum())


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """ROC AUC, PR AUC (average precision), Brier score and calibration error."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "calibration_error": expected_calibration_error(y, p),
    }


def baseline_scores(y_train: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    """Scores of the no-model baseline: every customer gets the training churn rate.

    This is the probabilistic form of "predict the majority class": it ranks no
    one above anyone else (ROC AUC 0.5, PR AUC equal to the churn rate).
    """
    rate = float(np.mean(y_train))
    p = np.full(len(y_test), rate)
    return {
        "roc_auc": 0.5,
        "pr_auc": float(np.mean(y_test)),
        "brier": float(brier_score_loss(y_test, p)),
        "calibration_error": abs(rate - float(np.mean(y_test))),
    }


@dataclass
class Evaluation:
    """Everything produced by `evaluate`."""

    scores: pd.DataFrame                 # one row per model plus the baseline (hold-out)
    cv_roc_auc: dict[str, float]         # out-of-fold ROC AUC on the training part
    best_name: str                       # model with the highest out-of-fold ROC AUC
    best_model: BaseEstimator            # that model, fitted on the whole training part
    oof_best: np.ndarray                 # its out-of-fold probabilities for the training rows
    test_proba: dict[str, np.ndarray]    # hold-out probabilities per model


def evaluate(train: pd.DataFrame, test: pd.DataFrame, folds: int = 5, seed: int = SEED) -> Evaluation:
    """Fit both models on `train`, score them on `test`.

    Model choice uses only out-of-fold predictions on the training part, so the
    hold-out scores of the chosen model are not flattered by the selection.
    """
    X_tr, y_tr = train[FEATURES], train[TARGET].to_numpy()
    X_te, y_te = test[FEATURES], test[TARGET].to_numpy()
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    rows = [{"model": "baseline_churn_rate", **baseline_scores(y_tr, y_te)}]
    cv_auc: dict[str, float] = {}
    oof: dict[str, np.ndarray] = {}
    fitted: dict[str, BaseEstimator] = {}
    test_proba: dict[str, np.ndarray] = {}
    for name, model in candidate_models().items():
        oof[name] = cross_val_predict(clone(model), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        cv_auc[name] = float(roc_auc_score(y_tr, oof[name]))
        fitted[name] = clone(model).fit(X_tr, y_tr)
        test_proba[name] = fitted[name].predict_proba(X_te)[:, 1]
        rows.append({"model": name, **score(y_te, test_proba[name])})

    best = max(cv_auc, key=cv_auc.get)
    return Evaluation(pd.DataFrame(rows), cv_auc, best, fitted[best], oof[best], test_proba)
