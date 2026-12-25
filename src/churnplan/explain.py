"""Per-customer reasons and the contact list."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from .data import FEATURES, VALUE_COLUMN
from .value import Economics, expected_net_value

# Suggested first step when a feature is the main reason a customer is flagged.
# These are starting points for a retention team, not tested interventions.
ACTIONS = {
    "complains": "resolve the open complaint before making any offer",
    "status": "reactivation offer (line is non-active)",
    "call_failure": "check network quality; acknowledge call failures",
    "seconds_of_use": "usage incentive (talk time bundle)",
    "frequency_of_use": "usage incentive (talk time bundle)",
    "frequency_of_sms": "usage incentive (SMS bundle)",
    "distinct_called_numbers": "usage incentive (friends-and-family plan)",
    "charge_amount": "review tariff fit",
    "tariff_plan": "review tariff fit",
    "subscription_length": "early-tenure onboarding call",
    "customer_value": "review tariff fit",
    "age": "general retention offer",
}


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def contributions(model: BaseEstimator, X: pd.DataFrame, reference: pd.Series) -> pd.DataFrame:
    """How much each feature pushes each customer's churn score up or down.

    For feature j the contribution is logit(p(x)) - logit(p(x with feature j
    replaced by its reference value)), where the reference is the median of
    the training customers. Positive means the customer's own value of that
    feature raises the predicted risk compared with a typical customer.
    The method works with any model that has `predict_proba`.
    """
    base = _logit(model.predict_proba(X[FEATURES])[:, 1])
    out = {}
    for feature in FEATURES:
        swapped = X[FEATURES].copy()
        swapped[feature] = reference[feature]
        swapped[feature] = swapped[feature].astype(X[feature].dtype)
        out[feature] = base - _logit(model.predict_proba(swapped)[:, 1])
    return pd.DataFrame(out, index=X.index)


def top_reasons(contrib: pd.DataFrame, k: int = 3) -> list[list[str]]:
    """Names of the k features that raise each customer's risk the most."""
    reasons = []
    values = contrib.to_numpy()
    names = np.array(contrib.columns)
    for row in values:
        order = np.argsort(-row, kind="stable")[:k]
        reasons.append([str(names[i]) for i in order if row[i] > 0])
    return reasons


def contact_list(
    model: BaseEstimator,
    customers: pd.DataFrame,
    reference: pd.Series,
    econ: Economics,
    threshold: float,
    k: int = 3,
) -> pd.DataFrame:
    """Ranked list of customers to contact, with reasons and a suggested first step.

    Customers at or above the probability threshold are listed, ordered by
    expected net value of the contact (highest first).
    """
    p = model.predict_proba(customers[FEATURES])[:, 1]
    chosen = customers[p >= threshold].copy()
    chosen["churn_probability"] = p[p >= threshold]
    chosen["expected_net_value"] = expected_net_value(chosen["churn_probability"], chosen[VALUE_COLUMN], econ)
    reasons = top_reasons(contributions(model, chosen, reference), k)
    chosen["top_reasons"] = ["; ".join(r) if r else "(no single feature stands out)" for r in reasons]
    chosen["suggested_first_step"] = [ACTIONS[r[0]] if r else "general retention offer" for r in reasons]
    cols = ["customer_id", "churn_probability", VALUE_COLUMN, "expected_net_value", "top_reasons", "suggested_first_step"]
    return chosen.sort_values("expected_net_value", ascending=False)[cols].reset_index(drop=True)
