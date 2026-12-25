"""Logic tests with hand-computed expectations (small fixtures, not real data)."""
import numpy as np
import pandas as pd
import pytest

from churnplan.data import FEATURES, clean_name, load_customers
from churnplan.explain import ACTIONS, contact_list, contributions, top_reasons
from churnplan.model import baseline_scores, calibration_table, expected_calibration_error
from churnplan.value import (
    Economics, best_threshold, compare_policies, expected_net_value, realised_net_value, threshold_curve,
)

ECON = Economics(offer_cost=10.0, save_rate=0.30)


def _fixture_csv(tmp_path, rows, header=None):
    header = header or ["Call  Failure", "Complains", "Subscription  Length", "Charge  Amount", "Seconds of Use",
                        "Frequency of use", "Frequency of SMS", "Distinct Called Numbers", "Age Group",
                        "Tariff Plan", "Status", "Age", "Customer Value", "Churn"]
    path = tmp_path / "fixture.csv"
    pd.DataFrame(rows, columns=header).to_csv(path, index=False)
    return path


ROW_A = [1, 0, 30, 0, 100, 10, 5, 4, 2, 1, 1, 25, 50.0, 0]
ROW_B = [9, 1, 12, 1, 20, 2, 0, 1, 3, 1, 2, 30, 5.0, 1]


def test_clean_name_collapses_double_spaces():
    assert clean_name("Call  Failure") == "call_failure"
    assert clean_name(" Seconds of Use ") == "seconds_of_use"


def test_load_customers_drops_exact_duplicates_and_keeps_row_numbers(tmp_path):
    path = _fixture_csv(tmp_path, [ROW_A, ROW_B, ROW_A, ROW_B[:-1] + [0]])
    df = load_customers(path)
    assert list(df["customer_id"]) == [1, 2, 4]  # row 3 repeats row 1
    assert len(load_customers(path, drop_duplicates=False)) == 4
    assert set(FEATURES) <= set(df.columns) and "churn" in df.columns


def test_load_customers_rejects_bad_tables(tmp_path):
    with pytest.raises(ValueError, match="churn column"):
        load_customers(_fixture_csv(tmp_path, [ROW_A[:-1] + [2]]))
    with pytest.raises(ValueError, match="missing values"):
        load_customers(_fixture_csv(tmp_path, [ROW_A, [None] + ROW_B[1:]]))
    short = _fixture_csv(tmp_path, [[0, 1]], header=["Complains", "Churn"])
    with pytest.raises(ValueError, match="missing columns"):
        load_customers(short)


def test_calibration_table_and_error():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    table = calibration_table(y, p, bins=2)
    assert list(table["customers"]) == [2, 2]
    assert table["mean_predicted"].tolist() == pytest.approx([0.15, 0.85])
    assert table["observed_rate"].tolist() == [0.0, 1.0]
    assert expected_calibration_error(y, p, bins=2) == pytest.approx(0.15)


def test_baseline_scores_by_hand():
    s = baseline_scores(np.array([0, 0, 0, 1]), np.array([0, 1]))
    assert s["roc_auc"] == 0.5 and s["pr_auc"] == 0.5
    assert s["brier"] == pytest.approx((0.25 ** 2 + 0.75 ** 2) / 2)
    assert s["calibration_error"] == pytest.approx(0.25)


def test_expected_and_realised_net_value():
    assert expected_net_value([0.5], [100.0], ECON)[0] == pytest.approx(5.0)   # 0.5*0.3*100 - 10
    assert expected_net_value([0.2], [100.0], ECON)[0] == pytest.approx(-4.0)
    # contact first two: a churner worth 100 (+30-10) and a stayer (-10)
    assert realised_net_value([True, True, False], [1, 0, 1], [100.0] * 3, ECON) == pytest.approx(10.0)
    assert realised_net_value([False] * 3, [1, 0, 1], [100.0] * 3, ECON) == 0.0


def test_threshold_curve_and_best_threshold():
    p, churned, value = [0.9, 0.6, 0.3], [1, 0, 1], [100.0] * 3
    curve = threshold_curve(p, churned, value, ECON)
    assert list(curve["contacted"]) == [0, 1, 2, 3]
    assert curve["net_value"].tolist() == pytest.approx([0.0, 20.0, 10.0, 30.0])
    assert best_threshold(p, churned, value, ECON) == pytest.approx(0.3)


def test_threshold_curve_contacts_tied_scores_together():
    curve = threshold_curve([0.5, 0.5, 0.1], [1, 0, 0], [100.0] * 3, ECON)
    assert list(curve["contacted"]) == [0, 2, 3]
    assert curve["net_value"].tolist() == pytest.approx([0.0, 10.0, 0.0])


def test_best_threshold_contacts_no_one_when_no_contact_pays():
    p = np.array([0.9, 0.4])
    t = best_threshold(p, [0, 0], [100.0, 100.0], ECON)
    assert t > p.max() and (p >= t).sum() == 0


def test_compare_policies_counts():
    table = compare_policies([0.9, 0.6, 0.3], [1, 0, 1], [100.0, 100.0, 10.0], ECON, threshold=0.5).set_index("policy")
    assert table.loc["contact_no_one", "net_value"] == 0.0
    assert table.loc["contact_everyone", "net_value"] == pytest.approx(20 - 10 + (3 - 10))
    assert table.loc["probability_threshold", "contacted"] == 2
    assert table.loc["probability_threshold", "precision"] == pytest.approx(0.5)
    # expected values: 17, 8, -9.1 -> the low-value customer is skipped
    assert table.loc["positive_expected_value", "contacted"] == 2


def test_economics_validation():
    with pytest.raises(ValueError):
        Economics(offer_cost=-1)
    with pytest.raises(ValueError):
        Economics(save_rate=1.5)


class _StubModel:
    """Risk depends on `complains` (log-odds +3) and `status` (+1 per unit); nothing else."""

    def predict_proba(self, X):
        z = -2.0 + 3.0 * X["complains"].to_numpy(float) + 1.0 * (X["status"].to_numpy(float) - 1)
        p = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - p, p])


def _stub_customers():
    base = dict(zip(FEATURES, [0.0] * len(FEATURES)))
    rows = [
        {**base, "status": 1, "complains": 1, "customer_value": 500.0},  # logit +1
        {**base, "status": 2, "complains": 1, "customer_value": 100.0},  # logit +2
        {**base, "status": 1, "complains": 0, "customer_value": 900.0},  # logit -2
    ]
    df = pd.DataFrame(rows)
    df.insert(0, "customer_id", [11, 12, 13])
    return df


def test_contributions_match_the_stub_model_exactly():
    df = _stub_customers()
    reference = pd.Series({**{f: 0.0 for f in FEATURES}, "status": 1.0})
    contrib = contributions(_StubModel(), df, reference)
    assert contrib["complains"].tolist() == pytest.approx([3.0, 3.0, 0.0])
    assert contrib["status"].tolist() == pytest.approx([0.0, 1.0, 0.0])
    assert contrib.drop(columns=["complains", "status"]).abs().to_numpy().max() == pytest.approx(0.0)
    assert top_reasons(contrib, k=3) == [["complains"], ["complains", "status"], []]


def test_contact_list_filters_by_threshold_and_ranks_by_expected_value():
    df = _stub_customers()
    reference = pd.Series({**{f: 0.0 for f in FEATURES}, "status": 1.0})
    plan = contact_list(_StubModel(), df, reference, ECON, threshold=0.5)
    # customer 13 (p = 0.12) is below the threshold; 11 outranks 12 on expected value
    assert list(plan["customer_id"]) == [11, 12]
    p11 = 1 / (1 + np.exp(-1.0))
    assert plan.loc[0, "expected_net_value"] == pytest.approx(p11 * 0.3 * 500 - 10)
    assert plan.loc[1, "top_reasons"] == "complains; status"
    assert (plan["suggested_first_step"] == ACTIONS["complains"]).all()


def test_every_feature_has_a_suggested_action():
    assert set(ACTIONS) == set(FEATURES)
