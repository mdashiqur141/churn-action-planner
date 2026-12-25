"""Loading and preparing the customer table."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data" / "customer_churn.csv"

TARGET = "churn"
VALUE_COLUMN = "customer_value"
# age_group is a one-to-one recoding of age in this data set, so it is left out.
FEATURES = [
    "call_failure", "complains", "subscription_length", "charge_amount", "seconds_of_use",
    "frequency_of_use", "frequency_of_sms", "distinct_called_numbers", "tariff_plan",
    "status", "age", "customer_value",
]


def clean_name(name: str) -> str:
    """'Call  Failure' -> 'call_failure' (collapse whitespace, lower case)."""
    return re.sub(r"\s+", "_", name.strip()).lower()


def load_customers(path: str | Path = DEFAULT_DATA, drop_duplicates: bool = True) -> pd.DataFrame:
    """Read the customer table.

    Column names are normalised. Exact duplicate rows are dropped by default:
    the file has no customer identifier, and identical rows on both sides of a
    train/test split would let a model score well by memorising them.
    The returned frame has a `customer_id` column holding the 1-based row
    number of the customer in the original file.
    """
    df = pd.read_csv(path)
    df.columns = [clean_name(c) for c in df.columns]
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("missing values found; this tool expects a complete table")
    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("churn column must contain only 0 and 1")
    df.insert(0, "customer_id", range(1, len(df) + 1))
    if drop_duplicates:
        df = df.drop_duplicates(subset=[c for c in df.columns if c != "customer_id"], keep="first")
    return df.reset_index(drop=True)
