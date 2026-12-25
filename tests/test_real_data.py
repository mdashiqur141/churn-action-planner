"""Tests that run the full pipeline on the vendored UCI Iranian Churn file."""
import hashlib

import numpy as np
import pandas as pd
import pytest

from churnplan.cli import main
from churnplan.data import DEFAULT_DATA, FEATURES, TARGET, VALUE_COLUMN, load_customers
from churnplan.explain import ACTIONS, contact_list
from churnplan.model import evaluate, split
from churnplan.value import Economics, best_threshold, compare_policies

SHA256 = "90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1"
ECON = Economics()


@pytest.fixture(scope="module")
def customers():
    return load_customers()


@pytest.fixture(scope="module")
def parts(customers):
    return split(customers)


@pytest.fixture(scope="module")
def evaluation(parts):
    return evaluate(*parts)


def test_file_is_the_documented_download():
    assert hashlib.sha256(DEFAULT_DATA.read_bytes()).hexdigest() == SHA256


def test_published_shape_and_churn_rate():
    raw = load_customers(drop_duplicates=False)
    assert len(raw) == 3150
    assert int(raw[TARGET].sum()) == 495  # 15.7% churners
    assert raw[FEATURES].notna().all().all()


def test_duplicates_and_redundant_column(customers):
    raw = load_customers(drop_duplicates=False)
    assert len(raw) - len(customers) == 300
    assert customers["customer_id"].is_unique
    # age_group is a relabelling of age, which is why it is not used as a feature
    assert (raw.groupby("age_group")["age"].nunique() == 1).all()
    assert "age_group" not in FEATURES


def test_split_is_stratified_disjoint_and_repeatable(customers, parts):
    train, test = parts
    assert len(train) + len(test) == len(customers)
    assert not set(train["customer_id"]) & set(test["customer_id"])
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.005
    again_train, _ = split(customers)
    assert list(again_train["customer_id"]) == list(train["customer_id"])


def test_models_clearly_beat_the_baseline_on_the_hold_out(evaluation):
    s = evaluation.scores.set_index("model")
    base = s.loc["baseline_churn_rate"]
    for name in ("logistic_regression", "gradient_boosting"):
        assert s.loc[name, "roc_auc"] > 0.90
        assert s.loc[name, "pr_auc"] > 3 * base["pr_auc"]
        assert s.loc[name, "brier"] < 0.6 * base["brier"]
    assert evaluation.best_name in ("logistic_regression", "gradient_boosting")
    assert evaluation.cv_roc_auc[evaluation.best_name] == max(evaluation.cv_roc_auc.values())


def test_hold_out_score_is_close_to_the_cross_validated_score(evaluation):
    s = evaluation.scores.set_index("model")
    for name, cv_auc in evaluation.cv_roc_auc.items():
        assert abs(s.loc[name, "roc_auc"] - cv_auc) < 0.03


def test_chosen_model_is_reasonably_calibrated(evaluation):
    s = evaluation.scores.set_index("model")
    assert s.loc[evaluation.best_name, "calibration_error"] < 0.05


def test_threshold_policy_beats_contacting_no_one_and_everyone(parts, evaluation):
    train, test = parts
    t = best_threshold(evaluation.oof_best, train[TARGET].to_numpy(), train[VALUE_COLUMN].to_numpy(), ECON)
    assert 0 < t < 1
    table = compare_policies(evaluation.test_proba[evaluation.best_name], test[TARGET].to_numpy(),
                             test[VALUE_COLUMN].to_numpy(), ECON, t).set_index("policy")
    assert table.loc["probability_threshold", "net_value"] > 0
    assert table.loc["probability_threshold", "net_value"] > table.loc["contact_everyone", "net_value"]
    assert table.loc["probability_threshold", "precision"] > 3 * table.loc["contact_everyone", "precision"]
    assert table.loc["contact_everyone", "contacted"] == len(test)


def test_prohibitive_offer_cost_means_contacting_no_one(parts, evaluation):
    train, _ = parts
    t = best_threshold(evaluation.oof_best, train[TARGET].to_numpy(), train[VALUE_COLUMN].to_numpy(),
                       Economics(offer_cost=1e6))
    assert (evaluation.oof_best >= t).sum() == 0


def test_contact_list_is_consistent(parts, evaluation):
    train, test = parts
    plan = contact_list(evaluation.best_model, test, train[FEATURES].median(), ECON, threshold=0.25)
    assert len(plan) > 0 and plan["customer_id"].is_unique
    assert set(plan["customer_id"]) <= set(test["customer_id"])
    assert (plan["churn_probability"] >= 0.25).all()
    assert plan["expected_net_value"].is_monotonic_decreasing
    expected = plan["churn_probability"] * ECON.save_rate * plan[VALUE_COLUMN] - ECON.offer_cost
    assert np.allclose(plan["expected_net_value"], expected)
    assert set(plan["suggested_first_step"]) <= set(ACTIONS.values()) | {"general retention offer"}
    # complaints are the dominant recorded reason among flagged customers
    assert plan["top_reasons"].str.contains("complains").mean() > 0.3


def test_cli_plan_writes_the_contact_list(tmp_path, capsys):
    main(["plan", "--top", "3", "--out", str(tmp_path)])
    assert "contact threshold" in capsys.readouterr().out
    out = pd.read_csv(tmp_path / "contact_list.csv")
    assert {"customer_id", "churn_probability", "expected_net_value", "top_reasons"} <= set(out.columns)
    assert len(pd.read_csv(tmp_path / "policies.csv")) == 4
