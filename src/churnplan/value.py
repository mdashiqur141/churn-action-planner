"""Expected-value arithmetic for retention contacts.

Assumptions (all user-adjustable):
  offer_cost : cost of contacting one customer with a retention offer
  save_rate  : share of would-be churners who stay because of the offer
  value      : what a retained customer is worth, per customer

A contacted customer who would have churned yields save_rate * value on
average; every contacted customer costs offer_cost. Customers who would have
stayed anyway yield nothing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Economics:
    offer_cost: float = 10.0
    save_rate: float = 0.30

    def __post_init__(self) -> None:
        if self.offer_cost < 0:
            raise ValueError("offer_cost must be non-negative")
        if not 0 <= self.save_rate <= 1:
            raise ValueError("save_rate must be between 0 and 1")


def expected_net_value(p: np.ndarray, value: np.ndarray, econ: Economics) -> np.ndarray:
    """Expected gain from contacting each customer, before knowing the outcome."""
    return np.asarray(p, float) * econ.save_rate * np.asarray(value, float) - econ.offer_cost


def realised_net_value(contact: np.ndarray, churned: np.ndarray, value: np.ndarray, econ: Economics) -> float:
    """Net value of a contact decision given who actually churned.

    Uses the average effect of the offer (save_rate) for each real churner.
    """
    contact = np.asarray(contact, bool)
    gain = np.asarray(churned, float) * econ.save_rate * np.asarray(value, float) - econ.offer_cost
    return float(gain[contact].sum())


def threshold_curve(p: np.ndarray, churned: np.ndarray, value: np.ndarray, econ: Economics) -> pd.DataFrame:
    """Realised net value of "contact everyone with probability >= t" for every useful t.

    Candidate thresholds are the distinct predicted probabilities, plus one
    above the maximum (contact no one).
    """
    p = np.asarray(p, float)
    gain = np.asarray(churned, float) * econ.save_rate * np.asarray(value, float) - econ.offer_cost
    order = np.argsort(-p, kind="stable")
    cum = np.cumsum(gain[order])
    sorted_p = p[order]
    last_of_tie = np.r_[sorted_p[1:] != sorted_p[:-1], True]  # contact whole tie groups
    curve = pd.DataFrame({
        "threshold": sorted_p[last_of_tie],
        "contacted": np.flatnonzero(last_of_tie) + 1,
        "net_value": cum[last_of_tie],
    })
    nobody = pd.DataFrame({"threshold": [np.nextafter(sorted_p[0], 2.0) if len(p) else 1.0],
                           "contacted": [0], "net_value": [0.0]})
    return pd.concat([nobody, curve], ignore_index=True)


def best_threshold(p: np.ndarray, churned: np.ndarray, value: np.ndarray, econ: Economics) -> float:
    """Threshold with the highest realised net value (highest threshold wins ties)."""
    curve = threshold_curve(p, churned, value, econ)
    return float(curve.loc[curve["net_value"].idxmax(), "threshold"])


def compare_policies(
    p: np.ndarray, churned: np.ndarray, value: np.ndarray, econ: Economics, threshold: float
) -> pd.DataFrame:
    """Realised net value of four contact policies on the same customers."""
    p = np.asarray(p, float)
    policies = {
        "contact_no_one": np.zeros(len(p), bool),
        "contact_everyone": np.ones(len(p), bool),
        "probability_threshold": p >= threshold,
        "positive_expected_value": expected_net_value(p, value, econ) > 0,
    }
    churned = np.asarray(churned)
    rows = []
    for name, contact in policies.items():
        n = int(contact.sum())
        rows.append({
            "policy": name,
            "contacted": n,
            "churners_reached": int(churned[contact].sum()),
            "precision": float(churned[contact].mean()) if n else float("nan"),
            "net_value": realised_net_value(contact, churned, value, econ),
        })
    return pd.DataFrame(rows)
