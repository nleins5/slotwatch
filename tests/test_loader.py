"""Unit tests for leak-free temporal splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from slotwatch.data.loader import temporal_split


def test_temporal_split_is_strictly_chronological() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(100),
            "TransactionDT": rng.permutation(100) * 60 + 86400,
            "isFraud": rng.integers(0, 2, 100),
        }
    )
    splits = temporal_split(df, train_ratio=0.70, val_ratio=0.15)
    assert len(splits.train) == 70
    assert len(splits.val) == 15
    assert len(splits.test) == 15
    assert splits.train["TransactionDT"].max() <= splits.val["TransactionDT"].min()
    assert splits.val["TransactionDT"].max() <= splits.test["TransactionDT"].min()


def test_temporal_split_rejects_bad_ratios() -> None:
    df = pd.DataFrame({"TransactionDT": [1, 2, 3]})
    with pytest.raises(ValueError):
        temporal_split(df, train_ratio=0.8, val_ratio=0.3)
