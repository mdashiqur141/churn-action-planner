"""Command line interface: python -m churnplan {evaluate,plan}."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .data import DEFAULT_DATA, FEATURES, TARGET, VALUE_COLUMN, load_customers
from .explain import contact_list
from .model import calibration_table, evaluate, split
from .value import Economics, best_threshold, compare_policies


def _prepare(args: argparse.Namespace):
    raw_rows = len(load_customers(args.data, drop_duplicates=False))
    df = load_customers(args.data)
    train, test = split(df, args.test_size)
    return raw_rows, df, train, test, evaluate(train, test)


def cmd_evaluate(args: argparse.Namespace) -> None:
    raw_rows, df, train, test, ev = _prepare(args)
    print(f"rows in file {raw_rows:,d}; after dropping exact duplicates {len(df):,d}; "
          f"churn rate {df[TARGET].mean():.1%}")
    print(f"train {len(train):,d} / hold-out {len(test):,d}\n")
    print("Hold-out scores")
    print(ev.scores.round(3).to_string(index=False))
    print("\nOut-of-fold ROC AUC on the training part (used to choose the model)")
    for name, auc in ev.cv_roc_auc.items():
        print(f"  {name:22s}{auc:.3f}")
    print(f"chosen model: {ev.best_name}\n")
    print("Calibration of the chosen model on the hold-out (fifths by predicted risk)")
    print(calibration_table(test[TARGET].to_numpy(), ev.test_proba[ev.best_name]).round(3).to_string(index=False))


def cmd_plan(args: argparse.Namespace) -> None:
    _, _, train, test, ev = _prepare(args)
    econ = Economics(args.offer_cost, args.save_rate)
    # threshold chosen on out-of-fold predictions for the training customers only
    threshold = best_threshold(ev.oof_best, train[TARGET].to_numpy(), train[VALUE_COLUMN].to_numpy(), econ)
    print(f"model: {ev.best_name}; offer cost {econ.offer_cost:g}, save rate {econ.save_rate:.0%}, "
          f"value column '{VALUE_COLUMN}'")
    print(f"contact threshold chosen on training data: {threshold:.3f}\n")
    print("Policies on the hold-out customers (net value in the units of the value column)")
    policies = compare_policies(ev.test_proba[ev.best_name], test[TARGET].to_numpy(),
                                test[VALUE_COLUMN].to_numpy(), econ, threshold)
    print(policies.round(3).to_string(index=False))
    plan = contact_list(ev.best_model, test, train[FEATURES].median(), econ, threshold)
    print(f"\nContact list for the hold-out customers: {len(plan):,d} customers; first {args.top}:")
    with pd.option_context("display.width", 220, "display.max_colwidth", 60):
        print(plan.head(args.top).round(3).to_string(index=False))
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        plan.to_csv(args.out / "contact_list.csv", index=False)
        policies.to_csv(args.out / "policies.csv", index=False)
        print(f"wrote {args.out / 'contact_list.csv'} and {args.out / 'policies.csv'}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="churnplan", description="Churn prediction and a costed retention contact list.")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--test-size", type=float, default=0.25)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("evaluate", help="compare models against the baseline on a hold-out").set_defaults(func=cmd_evaluate)
    plan = sub.add_parser("plan", help="choose a contact threshold and print the contact list")
    plan.add_argument("--offer-cost", type=float, default=Economics.offer_cost,
                      help="cost of one retention contact (assumption, default 10)")
    plan.add_argument("--save-rate", type=float, default=Economics.save_rate,
                      help="share of churners the offer retains (assumption, default 0.30)")
    plan.add_argument("--top", type=int, default=10)
    plan.add_argument("--out", type=Path, default=None)
    plan.set_defaults(func=cmd_plan)
    args = ap.parse_args(argv)
    args.func(args)
