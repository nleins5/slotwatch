"""Threshold-drift and cost-sensitivity analysis of the deployed scorer (real IEEE-CIS data).

All thresholds are chosen on VALIDATION and then evaluated on TEST; nothing is tuned on test.
Costs are ASSUMED business numbers: this script shows how much the conclusions depend on them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from slotwatch.analysis import (
    alert_rate_matched_threshold,
    calibration_gap,
    choose_budgets_by_cost,
    cost_change_vs_allow_all,
    drift_over_time,
)
from slotwatch.data import load_ieee_cis, temporal_split
from slotwatch.decision import Costs
from slotwatch.evaluation import fpr_at_threshold, recall_at_threshold, threshold_at_fpr
from slotwatch.features import build_feature_matrix
from slotwatch.models import rule_score


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("configs/ieee_cis.yaml"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.open(encoding="utf-8"))
    ds, ft, ev, cs = cfg["dataset"], cfg["features"], cfg["evaluation"], cfg["costs"]
    art = Path(cfg["artifacts"]["export_dir"])
    base_costs = Costs(cs["false_positive_suspend_usd"], cs["false_positive_challenge_usd"], cs["challenge_deterrence_rate"])

    df = load_ieee_cis(ds["processed_dir"], ds["raw_dir"])
    sp = temporal_split(df, ds["train_ratio"], ds["val_ratio"])
    _, X_va, X_te, _ = build_feature_matrix(sp, ft["max_device_accounts"], ft["max_holder_accounts"], ft["label_delay_days"])
    booster = lgb.Booster(model_file=str(art / "lgbm_seed0.txt"))
    names = booster.feature_name()
    y_va, y_te = sp.val["isFraud"].to_numpy(), sp.test["isFraud"].to_numpy()
    a_va, a_te = sp.val["TransactionAmt"].to_numpy(), sp.test["TransactionAmt"].to_numpy()
    s_va, s_te = booster.predict(X_va[names]), booster.predict(X_te[names])
    r_va, r_te = rule_score(sp.val, X_va), rule_score(sp.test, X_te)
    t_te = sp.test["TransactionDT"].to_numpy()
    t_va = sp.val["TransactionDT"].to_numpy()
    out: dict = {}

    # ---------------------------------------------------------------- A. calibration / prevalence
    print("=== A. Did the score distribution move between validation and test? ===")
    for name, y, p in (("validation", y_va, s_va), ("test", y_te, s_te)):
        g = calibration_gap(y, p)
        print(f"  {name:<11} mean predicted={g['mean_predicted']:.4f}  observed fraud rate={g['observed_rate']:.4f}  "
              f"median score={np.median(p):.4f}  share with score>0.5={np.mean(p > 0.5):.4f}")

    # ---------------------------------------------------------------- B. budget vs realised FPR
    print("\n=== B. Threshold chosen on validation -> realised clean-user FPR on test ===")
    print(f"  {'budget':>7}  {'val FPR':>8}  {'test FPR':>9}  {'ratio':>6}  {'test recall':>12}")
    rows = []
    for budget in (0.001, 0.005, 0.01, 0.03):
        t = threshold_at_fpr(y_va, s_va, budget)
        f_va, f_te = fpr_at_threshold(y_va, s_va, t), fpr_at_threshold(y_te, s_te, t)
        rec = recall_at_threshold(y_te, s_te, t)
        rows.append({"budget": budget, "val_fpr": f_va, "test_fpr": f_te, "recall": rec})
        print(f"  {budget:>7.3%}  {f_va:>8.3%}  {f_te:>9.3%}  {f_te / budget:>5.2f}x  {rec:>12.3%}")
    out["budget_vs_realised"] = rows

    # ---------------------------------------------------------------- C. three ways to set the 0.5% threshold
    print("\n=== C. Three ways to set the 0.5% SUSPEND threshold (all use validation only) ===")
    budget = ev["target_fpr"]
    t_val_all = threshold_at_fpr(y_va, s_va, budget)
    last = t_va >= t_va.max() - 7 * 86_400  # most recent 7 days of validation
    t_val_recent = threshold_at_fpr(y_va[last], s_va[last], budget)
    t_rate = alert_rate_matched_threshold(s_va, t_val_all, s_te)  # label-free, uses test SCORES only
    methods = {
        "validation, all days": t_val_all,
        "validation, last 7 days": t_val_recent,
        "alert-rate matched (label-free)": t_rate,
    }
    print(f"  {'method':<34}{'test FPR':>10}{'test recall':>13}{'alert rate':>12}")
    meth_rows = {}
    for name, t in methods.items():
        f, r, a = fpr_at_threshold(y_te, s_te, t), recall_at_threshold(y_te, s_te, t), float((s_te > t).mean())
        meth_rows[name] = {"threshold": t, "test_fpr": f, "test_recall": r, "alert_rate": a}
        print(f"  {name:<34}{f:>10.3%}{r:>13.3%}{a:>12.3%}")
    print("  (alert-rate matching uses the test SCORES but never test labels; it assumes fraud prevalence is stable)")
    out["threshold_methods"] = meth_rows

    # ---------------------------------------------------------------- D. drift over the test window
    print("\n=== D. Fixed validation threshold, week by week on TEST (SUSPEND, 0.5% budget) ===")
    wk = drift_over_time(t_te, y_te, s_te, t_val_all, bin_days=7)
    print(wk.round(4).to_string(index=False))
    print("  weekly bins are small: roughly +/-0.06 pts noise on FPR and +/-2 pts on recall (binomial)")
    out["weekly_drift"] = wk.to_dict(orient="records")

    # ---------------------------------------------------------------- E. cost sensitivity at fixed budgets
    t_s, t_c = t_val_all, threshold_at_fpr(y_va, s_va, ev["challenge_fpr"])
    rt_s, rt_c = threshold_at_fpr(y_va, r_va, ev["target_fpr"]), threshold_at_fpr(y_va, r_va, ev["challenge_fpr"])
    print("\n=== E. Cost change vs allow-all on TEST, fixed budgets (0.5% / 3%), varying ASSUMED costs ===")
    print("  rows: cost of wrongly suspending a clean user | columns: share of fraud a CHALLENGE stops")
    det_grid = (0.25, 0.5, 0.75, 0.9)
    sus_grid = (30.0, 120.0, 500.0, 2000.0, 10_000.0)
    print(f"  {'LightGBM':<10}" + "".join(f"{f'det {d:.0%}':>10}" for d in det_grid))
    sens = []
    for sus in sus_grid:
        line = f"  ${sus:<9,.0f}"
        for d in det_grid:
            c = cost_change_vs_allow_all(y_te, a_te, s_te, t_c, t_s, Costs(sus, base_costs.false_positive_challenge, d))
            line += f"{c['change']:>+10.1%}"
            sens.append({"suspend_cost": sus, "deterrence": d, "model": "lightgbm", "change": c["change"]})
        print(line)
    print(f"  {'Rule':<10}" + "".join(f"{f'det {d:.0%}':>10}" for d in det_grid))
    for sus in sus_grid:
        line = f"  ${sus:<9,.0f}"
        for d in det_grid:
            c = cost_change_vs_allow_all(y_te, a_te, r_te, rt_c, rt_s, Costs(sus, base_costs.false_positive_challenge, d))
            line += f"{c['change']:>+10.1%}"
            sens.append({"suspend_cost": sus, "deterrence": d, "model": "rule", "change": c["change"]})
        print(line)
    out["cost_sensitivity"] = sens

    print("\n  Challenge friction cost (suspend cost fixed at $120, deterrence 75%):")
    for fc in (0.5, 2.5, 10.0, 25.0):
        c = cost_change_vs_allow_all(y_te, a_te, s_te, t_c, t_s, Costs(120.0, fc, 0.75))
        print(f"    ${fc:>5.1f} per challenge -> {c['change']:+.1%} vs allow-all")

    # ---------------------------------------------------------------- F. cost-optimal budgets (chosen on validation)
    print("\n=== F. Budgets chosen to MINIMISE cost on validation, then scored on TEST ===")
    print(f"  {'suspend $':>10} {'deterrence':>11}  {'chosen budgets (susp / chal)':<30}{'val cost chg':>13}{'test cost chg':>14}{'test FPR(susp)':>16}")
    opt_rows = []
    for sus in (30.0, 120.0, 500.0, 2000.0):
        for d in (0.5, 0.75):
            costs = Costs(sus, base_costs.false_positive_challenge, d)
            pick = choose_budgets_by_cost(y_va, s_va, a_va, costs)
            val_chg = cost_change_vs_allow_all(y_va, a_va, s_va, pick["t_challenge"], pick["t_suspend"], costs)["change"]
            te = cost_change_vs_allow_all(y_te, a_te, s_te, pick["t_challenge"], pick["t_suspend"], costs)
            f_te = fpr_at_threshold(y_te, s_te, pick["t_suspend"])
            opt_rows.append({"suspend_cost": sus, "deterrence": d, "suspend_fpr": pick["suspend_fpr"],
                             "challenge_fpr": pick["challenge_fpr"], "val_change": val_chg, "test_change": te["change"], "test_fpr": f_te})
            print(f"  {sus:>10,.0f} {d:>11.0%}  {f'{pick['suspend_fpr']:.2%} / {pick['challenge_fpr']:.1%}':<30}{val_chg:>+13.1%}{te['change']:>+14.1%}{f_te:>16.3%}")
    out["cost_optimal"] = opt_rows

    (art / "policy_analysis.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"\nSaved {art / 'policy_analysis.json'}")


if __name__ == "__main__":
    main()
