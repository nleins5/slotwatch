"""Train, ablate, and evaluate the Trust & Safety scorer on the real IEEE-CIS data.

Discipline (decided before looking at results):
  * temporal 70/15/15 split; features never use val/test labels;
  * the validation split drives early stopping, ablations, label-delay choice and thresholds;
  * the test split is scored ONCE, for the final model and the baselines.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from slotwatch.data import load_ieee_cis, temporal_split
from slotwatch.decision import ALLOW, CHALLENGE, SUSPEND, Costs, assign_tiers, expected_cost
from slotwatch.evaluation import (
    block_bootstrap_ci,
    fpr_at_threshold,
    pr_auc,
    recall_at_fpr,
    recall_at_threshold,
    roc_auc,
    threshold_at_fpr,
)
from slotwatch.features import FEATURE_DESCRIPTIONS, build_feature_matrix
from slotwatch.features.pipeline import CATEGORICAL_RAW_COLS, NUMERIC_RAW_COLS
from slotwatch.models import reason_codes, rule_score, train_scorer

ENTITY_HISTORY = ["risk_card", "risk_holder", "risk_device", "hist_n_card", "hist_n_holder", "hist_n_device"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("configs/ieee_cis.yaml"))
    p.add_argument("--ablation-seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--skip-ablation", action="store_true")
    p.add_argument("--ablation-only", action="store_true", help="Stop after the validation ablations.")
    p.add_argument("--skip-delay", action="store_true", help="Skip the label-delay sensitivity runs.")
    return p.parse_args()


def feature_groups(cols: list[str]) -> dict[str, list[str]]:
    graph = [c for c in cols if c.startswith("graph_") or c in ("risk_component", "hist_n_component")]
    velocity = [c for c in cols if re.match(r"(card|acct|device)_(tx_count_|seconds_since_prev)", c)]
    entity_hist = [c for c in cols if c in ENTITY_HISTORY]
    raw = [c for c in cols if c in NUMERIC_RAW_COLS + CATEGORICAL_RAW_COLS]
    return {"graph": graph, "velocity": velocity, "entity_history": entity_hist, "raw": raw}


def mean_std(values: list[float]) -> str:
    a = np.asarray(values)
    return f"{a.mean():.4f} +/- {a.std():.4f}"


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.open(encoding="utf-8"))
    ds, ft, ev, cs = cfg["dataset"], cfg["features"], cfg["evaluation"], cfg["costs"]
    seeds = cfg["training"]["seeds"]
    export = Path(cfg["artifacts"]["export_dir"])
    export.mkdir(parents=True, exist_ok=True)
    costs = Costs(cs["false_positive_suspend_usd"], cs["false_positive_challenge_usd"], cs["challenge_deterrence_rate"])

    t0 = time.time()
    df = load_ieee_cis(ds["processed_dir"], ds["raw_dir"])
    splits = temporal_split(df, ds["train_ratio"], ds["val_ratio"])
    y_tr, y_va, y_te = (splits.train["isFraud"].to_numpy(), splits.val["isFraud"].to_numpy(), splits.test["isFraud"].to_numpy())

    def build(delay: float):
        return build_feature_matrix(
            splits,
            max_device_accounts=ft["max_device_accounts"],
            max_holder_accounts=ft["max_holder_accounts"],
            label_delay_days=delay,
        )

    X_tr, X_va, X_te, graph = build(ft["label_delay_days"])
    cols = list(X_tr.columns)
    groups = feature_groups(cols)
    print(f"Features: {len(cols)} | train={len(X_tr):,} val={len(X_va):,} test={len(X_te):,} | build {time.time() - t0:.0f}s")
    print(f"Label delay assumption: {ft['label_delay_days']} days | fraud rate train/val/test = "
          f"{y_tr.mean():.2%} / {y_va.mean():.2%} / {y_te.mean():.2%}")

    # ------------------------------------------------------------------ ablations (VALIDATION only)
    if not args.skip_ablation:
        print("\n=== ABLATIONS on VALIDATION (mean +/- std over seeds; test is not touched) ===")
        configs = {
            "full": cols,
            "- graph": [c for c in cols if c not in groups["graph"]],
            "- velocity": [c for c in cols if c not in groups["velocity"]],
            "- entity history": [c for c in cols if c not in groups["entity_history"]],
            "- graph - entity history": [c for c in cols if c not in groups["graph"] + groups["entity_history"]],
            "raw Vesta columns only": groups["raw"],
            "engineered only (no raw)": [c for c in cols if c not in groups["raw"]],
        }
        print(f"{'config':<26}{'#feat':>6}  {'val PR-AUC':<18}{'val Recall@0.5%FPR':<22}")
        for name, use in configs.items():
            pr, rc = [], []
            for s in args.ablation_seeds:
                sc = train_scorer(X_tr[use], y_tr, X_va[use], y_va, seed=s)
                p = sc.predict(X_va)
                pr.append(pr_auc(y_va, p))
                rc.append(recall_at_fpr(y_va, p, ev["target_fpr"]))
            print(f"{name:<26}{len(use):>6}  {mean_std(pr):<18}{mean_std(rc):<22}")

        print("\n=== LABEL-DELAY SENSITIVITY on VALIDATION (full model, seed 0) ===")
        for delay in (() if args.skip_delay else (0.0, 7.0, 30.0)):
            a, b_, c_, _ = build(delay)
            sc = train_scorer(a, y_tr, b_, y_va, seed=0)
            p = sc.predict(b_)
            print(f"  delay={delay:>4.0f} days  val PR-AUC={pr_auc(y_va, p):.4f}  Recall@0.5%FPR={recall_at_fpr(y_va, p, ev['target_fpr']):.4f}")

    if args.ablation_only:
        return

    # ------------------------------------------------------------------ final model + baselines
    print("\n=== FINAL MODEL (deployed scorer = seed 0) ===")
    scorers = [train_scorer(X_tr, y_tr, X_va, y_va, seed=s) for s in seeds]
    deployed = scorers[0]
    print(f"best iteration (seed 0): {deployed.best_iteration}")

    p_va, p_te = deployed.predict(X_va), deployed.predict(X_te)
    r_va, r_te = rule_score(splits.val, X_va), rule_score(splits.test, X_te)

    t_susp = threshold_at_fpr(y_va, p_va, ev["target_fpr"])
    t_chal = threshold_at_fpr(y_va, p_va, ev["challenge_fpr"])
    rt_susp = threshold_at_fpr(y_va, r_va, ev["target_fpr"])
    rt_chal = threshold_at_fpr(y_va, r_va, ev["challenge_fpr"])

    day_te = (splits.test["TransactionDT"].to_numpy() // 86_400).astype(int)
    pr_lo, pr_hi = block_bootstrap_ci(pr_auc, y_te, p_te, day_te)
    print(f"\n=== TEST (scored once). Thresholds were chosen on VALIDATION. ===")
    print(f"{'model':<14}{'PR-AUC':<26}{'ROC-AUC':<10}{'Recall@val-thr (FPR)':<30}{'Oracle Recall@0.5%':<20}")
    for name, s_te, thr in (("LightGBM", p_te, t_susp), ("Rule baseline", r_te, rt_susp)):
        lo, hi = (pr_lo, pr_hi) if name == "LightGBM" else block_bootstrap_ci(pr_auc, y_te, s_te, day_te)
        rec = recall_at_threshold(y_te, s_te, thr)
        fpr = fpr_at_threshold(y_te, s_te, thr)
        print(f"{name:<14}{pr_auc(y_te, s_te):.4f} [{lo:.4f},{hi:.4f}]   {roc_auc(y_te, s_te):<10.4f}"
              f"{rec:.4f} (FPR {fpr:.4f})".ljust(30) + f"{recall_at_fpr(y_te, s_te, ev['target_fpr']):.4f}")
    print(f"{'Allow-all':<14}PR-AUC={y_te.mean():.4f} (prevalence) | accuracy={1 - y_te.mean():.2%} | recall=0")
    print(f"\nSeed variance on test PR-AUC (reporting only): "
          f"{mean_std([pr_auc(y_te, s.predict(X_te)) for s in scorers])}")

    # ------------------------------------------------------------------ tiers and cost
    amt_te = splits.test["TransactionAmt"].to_numpy()
    print("\n=== ACTION TIERS on TEST (thresholds from validation) ===")
    policies = {
        "LightGBM": assign_tiers(p_te, t_chal, t_susp),
        "Rule baseline": assign_tiers(r_te, rt_chal, rt_susp),
        "Allow-all": np.full(len(y_te), ALLOW, dtype=np.int8),
    }
    summary = {}
    for name, tiers in policies.items():
        cost = expected_cost(y_te, amt_te, tiers, costs)
        flagged = tiers > ALLOW
        row = {
            "suspend_n": int((tiers == SUSPEND).sum()),
            "challenge_n": int((tiers == CHALLENGE).sum()),
            "fraud_caught_suspend": float((tiers[y_te == 1] == SUSPEND).mean()),
            "fraud_caught_any": float(flagged[y_te == 1].mean()),
            "clean_suspended": float((tiers[y_te == 0] == SUSPEND).mean()),
            "clean_challenged": float((tiers[y_te == 0] == CHALLENGE).mean()),
            **cost,
        }
        summary[name] = row
        print(f"  {name:<14} SUSPEND={row['suspend_n']:>5} CHALLENGE={row['challenge_n']:>6} | fraud caught: "
              f"suspend {row['fraud_caught_suspend']:.1%}, any-action {row['fraud_caught_any']:.1%} | clean hit: "
              f"suspend {row['clean_suspended']:.2%}, challenge {row['clean_challenged']:.2%} | "
              f"cost ${row['total']:,.0f} (fraud loss ${row['fraud_loss']:,.0f} + FP ${row['false_positive_cost']:,.0f})")
    base = summary["Allow-all"]["total"]
    for name in ("LightGBM", "Rule baseline"):
        print(f"  -> {name}: cost change vs allow-all = {(summary[name]['total'] - base) / base:+.1%}  (cost model uses ASSUMED business costs)")

    # ------------------------------------------------------------------ reason codes
    top = np.argsort(-p_te)[:5]
    contrib = deployed.contributions(X_te.iloc[top])
    print("\n=== TreeSHAP REASON CODES for the 5 highest-risk TEST transactions ===")
    for i, codes in zip(top, reason_codes(contrib, deployed.feature_names, FEATURE_DESCRIPTIONS, top_k=3)):
        print(f"  tx {int(splits.test.loc[i, 'TransactionID'])} | score={p_te[i]:.3f} | fraud={int(y_te[i])} | amount=${amt_te[i]:,.2f}")
        for feat, desc, val in codes:
            print(f"      +{val:.2f}  {desc}  [{feat} = {X_te.loc[i, feat]:.4g}]")

    # ------------------------------------------------------------------ artifacts
    deployed.booster.save_model(str(export / "lgbm_seed0.txt"), num_iteration=deployed.best_iteration)
    thresholds = {
        "suspend": t_susp, "challenge": t_chal,
        "rule_suspend": rt_susp, "rule_challenge": rt_chal,
        "target_fpr": ev["target_fpr"], "challenge_fpr": ev["challenge_fpr"],
        "label_delay_days": ft["label_delay_days"],
    }
    (export / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    (export / "metrics.json").write_text(json.dumps({"policies": summary}, indent=2), encoding="utf-8")
    pd.DataFrame(
        {
            "TransactionID": splits.test["TransactionID"].to_numpy(),
            "isFraud": y_te,
            "amount": amt_te,
            "score": p_te,
            "tier": policies["LightGBM"],
        }
    ).to_parquet(export / "test_scores.parquet", compression="zstd")
    pd.DataFrame({"feature": deployed.feature_names, "gain": deployed.booster.feature_importance("gain")}).sort_values(
        "gain", ascending=False
    ).to_csv(export / "feature_importance.csv", index=False)
    print(f"\nSaved artifacts to {export}/ | total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
