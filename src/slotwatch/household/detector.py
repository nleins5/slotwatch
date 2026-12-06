"""Group-level detector, enforcement ladder and the evasion study (all on SIMULATED data)."""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from slotwatch.evaluation.metrics import (
    fpr_at_threshold, pr_auc, recall_at_threshold, threshold_at_fpr,
)
from slotwatch.household.features import ALL_FEATURES, FAMILIES, build_group_features
from slotwatch.household.simulator import SimConfig, simulate

PARAMS = {
    "objective": "binary", "metric": "average_precision", "learning_rate": 0.05, "num_leaves": 15,
    "min_child_samples": 20, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
    "lambda_l2": 5.0, "verbosity": -1, "num_threads": 0,
}


@dataclass
class Dataset:
    X: pd.DataFrame
    y: np.ndarray
    truth_type: np.ndarray
    spoof_share: np.ndarray
    component: np.ndarray


def make_dataset(n_groups: int, evasion: float, seed: int, resale_rate: float = 0.05,
                 tunnel_flag: float = 0.3) -> Dataset:
    data = simulate(SimConfig(n_groups=n_groups, resale_rate=resale_rate, evasion=evasion, seed=seed,
                              tunnel_flag_prob=tunnel_flag))
    F = build_group_features(data)
    g = data.groups.set_index("group_id").loc[F.index]
    return Dataset(F[ALL_FEATURES].astype(float), g["truth_resale"].to_numpy(), g["truth_type"].to_numpy(),
                   g["truth_spoof_share"].to_numpy(), F["component_id"].to_numpy())


def split_by_component(ds: Dataset, val_share: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Whole seller rings go to ONE side, so no operator appears in both train and validation."""
    rng = np.random.default_rng(seed)
    comps = np.unique(ds.component)
    val_c = set(rng.choice(comps, int(len(comps) * val_share), replace=False))
    is_val = np.array([c in val_c for c in ds.component])
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def subset(ds: Dataset, idx: np.ndarray) -> Dataset:
    return Dataset(ds.X.iloc[idx], ds.y[idx], ds.truth_type[idx], ds.spoof_share[idx], ds.component[idx])


@dataclass
class GroupModel:
    booster: lgb.Booster
    features: list[str]
    best_iteration: int

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(X[self.features], num_iteration=self.best_iteration)

    def contributions(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(X[self.features], num_iteration=self.best_iteration, pred_contrib=True)


def fit_group_model(train: Dataset, val: Dataset, features: list[str], seed: int = 0) -> GroupModel:
    """Fit on train; validation is only used to stop boosting early."""
    p = {**PARAMS, "seed": seed}
    dtr = lgb.Dataset(train.X[features], train.y)
    dva = lgb.Dataset(val.X[features], val.y, reference=dtr)
    b = lgb.train(p, dtr, 600, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
    return GroupModel(b, list(features), int(b.best_iteration or 600))


def feature_sets() -> dict[str, list[str]]:
    sets = {f"only:{name}": cols for name, cols in FAMILIES.items()}
    sets["all"] = ALL_FEATURES
    for name in FAMILIES:
        sets[f"all-minus:{name}"] = [c for c in ALL_FEATURES if c not in FAMILIES[name]]
    return sets


# ---------------------------------------------------------------------------------------------
# Enforcement ladder, copied from what Google publicly describes for YouTube Premium Family:
#   flagged member -> notice (14 days) -> verify / fix -> otherwise benefits paused.
# The pass rates below are ASSUMPTIONS, not measurements.
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LadderAssumptions:
    honest_verify_pass: dict[str, float] = field(default_factory=lambda: {
        "nuclear": 0.97,          # lives in the household: re-verification just works
        "student_away": 0.60,     # can pass only while visiting home
        "traveler": 0.90,         # passes once back
        "vpn_user": 0.90,
        "remote_relative": 0.20,  # truly outside the household: usually fails (a real policy breach)
        "same_city_adult": 0.45,  # only passes while physically at the family home
        "roommates": 0.95,        # genuinely share the flat
    })
    farmed_verify_pass: float = 0.05


def run_ladder(score, truth_type, spoof_share, t_challenge, t_suspend, rng, a: LadderAssumptions = LadderAssumptions()):
    """Apply notice-then-pause. Returns outcome rates by group type.

    * score > t_suspend                -> paused immediately
    * t_challenge < score <= t_suspend -> notice + re-verification; failing it -> paused
    * otherwise                        -> untouched
    """
    score = np.asarray(score)
    n = len(score)
    pass_p = np.array([
        a.honest_verify_pass.get(t, a.farmed_verify_pass if t == "farmed" else 0.0) if t != "marketplace" else 0.0
        for t in truth_type
    ])
    market = truth_type == "marketplace"
    pass_p[market] = spoof_share[market]  # a spoofing buyer can satisfy a location check
    passed = rng.random(n) < pass_p
    suspended = score > t_suspend
    challenged = (score > t_challenge) & ~suspended
    paused = suspended | (challenged & ~passed)
    warned_cleared = challenged & passed
    direct = score > t_challenge  # counterfactual: no verification step at all
    rows = {}
    for t in np.unique(truth_type):
        m = truth_type == t
        rows[str(t)] = dict(n=int(m.sum()), paused=float(paused[m].mean()),
                            warned_then_cleared=float(warned_cleared[m].mean()),
                            paused_without_verification_step=float(direct[m].mean()))
    return rows


def evaluate(model: GroupModel, val: Dataset, test: Dataset, budgets=(0.005, 0.01, 0.03)) -> dict:
    """Thresholds come from VALIDATION; they are applied unchanged to test."""
    sv, st = model.predict(val.X), model.predict(test.X)
    out = {"pr_auc": pr_auc(test.y, st), "budgets": {}}
    for b in budgets:
        thr = threshold_at_fpr(val.y, sv, b)
        out["budgets"][str(b)] = {
            "threshold": thr,
            "test_fpr": fpr_at_threshold(test.y, st, thr),
            "test_recall": recall_at_threshold(test.y, st, thr),
        }
    return out
