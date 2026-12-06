"""LightGBM scorer with native TreeSHAP reason codes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from slotwatch.features.pipeline import CATEGORICAL_RAW_COLS

DEFAULT_PARAMS: dict = {
    "objective": "binary",
    "metric": "average_precision",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 5.0,
    "verbosity": -1,
    "num_threads": 0,
}


@dataclass
class TrainedScorer:
    booster: lgb.Booster
    feature_names: list[str]
    best_iteration: int

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(X[self.feature_names], num_iteration=self.best_iteration)

    def contributions(self, X: pd.DataFrame) -> np.ndarray:
        """Exact TreeSHAP contributions in log-odds, shape [n, n_features + 1] (last = bias)."""
        return self.booster.predict(
            X[self.feature_names], num_iteration=self.best_iteration, pred_contrib=True
        )


def train_scorer(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    params: dict | None = None,
    seed: int = 0,
    max_rounds: int = 2000,
    early_stopping_rounds: int = 100,
) -> TrainedScorer:
    """Fit on train; the validation split is used ONLY for early stopping (never test)."""
    cols = list(X_train.columns)
    cat_cols = [c for c in cols if c in CATEGORICAL_RAW_COLS]
    p = {**DEFAULT_PARAMS, **(params or {}), "seed": seed}
    dtrain = lgb.Dataset(X_train, y_train, categorical_feature=cat_cols, free_raw_data=False)
    dval = lgb.Dataset(X_val[cols], y_val, categorical_feature=cat_cols, reference=dtrain)
    booster = lgb.train(
        p,
        dtrain,
        num_boost_round=max_rounds,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False), lgb.log_evaluation(0)],
    )
    return TrainedScorer(booster, cols, int(booster.best_iteration or max_rounds))


def reason_codes(
    contributions: np.ndarray,
    feature_names: Sequence[str],
    descriptions: dict[str, str],
    top_k: int = 3,
) -> list[list[tuple[str, str, float]]]:
    """Top-k features pushing each row's score UP, as (feature, description, log-odds)."""
    contrib = np.asarray(contributions)[:, : len(feature_names)]
    out: list[list[tuple[str, str, float]]] = []
    for row in contrib:
        idx = np.argsort(-row)[:top_k]
        out.append(
            [(feature_names[i], descriptions.get(feature_names[i], feature_names[i]), float(row[i])) for i in idx if row[i] > 0]
        )
    return out
