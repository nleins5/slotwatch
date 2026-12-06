"""Family-plan resale study on SIMULATED data (see docs/family_plan_resale_detection.md).

For every seed it
  1. simulates a training platform (sellers ignore detection, evasion=0) and a "retrained" one
     (half of the sellers adapt, evasion=0.5), each split by seller ring into train/validation;
  2. trains one LightGBM per signal family, an all-signals model and 'all minus one family' models;
  3. scores FRESH test platforms at evasion 0, .25, .5, .75, 1 with validation-chosen thresholds;
  4. runs the notice-then-pause ladder and per-type error tables for the all-signals model.
Results: artifacts/family_plan/results.json (+ example flags with reason codes).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from slotwatch.household.detector import (
    fit_group_model, evaluate, feature_sets, make_dataset, run_ladder, split_by_component, subset,
)
from slotwatch.household.features import DESCRIPTIONS
from slotwatch.models.lgbm import reason_codes
from slotwatch.evaluation.metrics import threshold_at_fpr

LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]
STEALTH = [0.3, 0.1, 0.0]  # chance a home-router tunnel is flagged as proxy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-groups", type=int, default=20_000)
    ap.add_argument("--out", default="artifacts/family_plan")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    sets = feature_sets()
    raw: dict = {"regimes": {}, "types": {}, "ladder": {}, "stealth": {}}
    examples = []
    for seed in range(args.seeds):
        print(f"=== seed {seed}", flush=True)
        tests = {e: make_dataset(args.n_groups, e, 1000 + 10 * seed + i) for i, e in enumerate(LEVELS)}
        for regime, train_e in (("naive", 0.0), ("retrained", 0.5)):
            full = make_dataset(args.n_groups, train_e, 100 + seed)
            tr_i, va_i = split_by_component(full, 0.3, seed)
            tr, va = subset(full, tr_i), subset(full, va_i)
            for name, cols in sets.items():
                m = fit_group_model(tr, va, cols, seed)
                for e, te in tests.items():
                    raw["regimes"].setdefault(regime, {}).setdefault(name, {}).setdefault(str(e), []).append(
                        evaluate(m, va, te))
                if name != "all":
                    continue
                # per-type breakdown and ladder for the all-signals model
                sv = m.predict(va.X)
                t_ch = threshold_at_fpr(va.y, sv, 0.03)
                t_su = threshold_at_fpr(va.y, sv, 0.003)
                rng = np.random.default_rng(seed)
                for e, te in tests.items():
                    s = m.predict(te.X)
                    per = {}
                    for t in np.unique(te.truth_type):
                        mask = te.truth_type == t
                        per[str(t)] = float((s[mask] > threshold_at_fpr(va.y, sv, 0.01)).mean())
                    raw["types"].setdefault(regime, {}).setdefault(str(e), []).append(per)
                    raw["ladder"].setdefault(regime, {}).setdefault(str(e), []).append(
                        run_ladder(s, te.truth_type, te.spoof_share, t_ch, t_su, rng))
                if regime == "naive" and seed == 0:
                    te = tests[0.0]
                    s = m.predict(te.X)
                    top = np.argsort(-s)[:200]
                    contrib = m.contributions(te.X.iloc[top])
                    reasons = reason_codes(contrib, m.features, DESCRIPTIONS, top_k=3)
                    for j, i in enumerate(top[::10][:20]):
                        examples.append(dict(
                            group_id=int(te.X.index[i]), score=float(s[i]), truth=str(te.truth_type[i]),
                            reasons=[r[1] for r in reasons[list(top).index(i)]]))
                    m.booster.save_model(str(out_dir / "group_model_seed0.txt"))

    # Stealth sensitivity: how well does a RETRAINED defender do if home-router tunnels are rarely flagged?
    for seed in range(args.seeds):
        for flag in STEALTH:
            full = make_dataset(args.n_groups, 0.5, 200 + seed, tunnel_flag=flag)
            tr_i, va_i = split_by_component(full, 0.3, seed)
            tr, va = subset(full, tr_i), subset(full, va_i)
            te = make_dataset(args.n_groups, 1.0, 2000 + seed, tunnel_flag=flag)
            for name, cols in sets.items():
                if not (name == "all" or name.startswith("only:") or name.startswith("all-minus:")):
                    continue
                m = fit_group_model(tr, va, cols, seed)
                raw["stealth"].setdefault(str(flag), {}).setdefault(name, []).append(evaluate(m, va, te))

    def mean_sd(vals):
        return {"mean": float(np.mean(vals)), "sd": float(np.std(vals))}

    summary = {"n_seeds": args.seeds, "n_groups": args.n_groups, "regimes": {}}
    for regime, by_set in raw["regimes"].items():
        summary["regimes"][regime] = {}
        for name, by_e in by_set.items():
            summary["regimes"][regime][name] = {}
            for e, runs in by_e.items():
                summary["regimes"][regime][name][e] = {
                    "pr_auc": mean_sd([r["pr_auc"] for r in runs]),
                    **{f"recall@fpr{b}": mean_sd([r["budgets"][b]["test_recall"] for r in runs]) for b in runs[0]["budgets"]},
                    **{f"realised_fpr@{b}": mean_sd([r["budgets"][b]["test_fpr"] for r in runs]) for b in runs[0]["budgets"]},
                }
    summary["stealth_retrained_test_evasion_1.0"] = {
        flag: {name: {f"recall@fpr{b}": mean_sd([r["budgets"][b]["test_recall"] for r in runs]) for b in ("0.005", "0.01", "0.03")}
               for name, runs in by_set.items()}
        for flag, by_set in raw["stealth"].items()
    }
    summary["flag_rate_by_type_at_1pct_budget"] = {
        regime: {e: {t: mean_sd([r[t] for r in runs if t in r]) for t in runs[0]} for e, runs in by_e.items()}
        for regime, by_e in raw["types"].items()
    }
    summary["ladder"] = {
        regime: {e: {t: {k: mean_sd([r[t][k] for r in runs if t in r]) for k in ("paused", "warned_then_cleared", "paused_without_verification_step")}
                     for t in runs[0]} for e, runs in by_e.items()}
        for regime, by_e in raw["ladder"].items()
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(examples).to_json(out_dir / "example_flags.json", orient="records", indent=2)
    print(f"wrote {out_dir/'results.json'}")


if __name__ == "__main__":
    main()
