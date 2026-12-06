"""Load IEEE-CIS transaction + identity logs and split strictly by time."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Interpretable Trust & Safety columns across the 4 pillars (out of 434 total columns):
#  1. Payment & Billing: TransactionAmt, ProductCD, card1..card6, addr1, addr2, dist1, dist2, P/R_emaildomain
#  2. Session & Device:  DeviceType, DeviceInfo, id_12, id_15, id_16, id_28..id_38
#  3. Entity Counts:     C1..C14, M1..M9
#  4. Time & Velocity:   TransactionDT, D1..D15
TRANSACTION_CORE_COLS: list[str] = [
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "dist1",
    "dist2",
    "P_emaildomain",
    "R_emaildomain",
    *[f"C{i}" for i in range(1, 15)],
    *[f"D{i}" for i in range(1, 16)],
    *[f"M{i}" for i in range(1, 10)],
]

IDENTITY_CORE_COLS: list[str] = [
    "TransactionID",
    "DeviceType",
    "DeviceInfo",
    "id_01",
    "id_02",
    "id_12",
    "id_15",
    "id_16",
    "id_28",
    "id_29",
    "id_30",
    "id_31",
    "id_33",
    "id_35",
    "id_36",
    "id_37",
    "id_38",
]

CORE_COLUMNS: list[str] = TRANSACTION_CORE_COLS + [
    c for c in IDENTITY_CORE_COLS if c != "TransactionID"
]


@dataclass(frozen=True)
class TemporalSplits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def load_ieee_cis(
    processed_dir: str | Path = "data/processed/ieee_cis.nosync",
    raw_dir: str | Path = "data/raw/ieee_cis.nosync",
    core_only: bool = True,
) -> pd.DataFrame:
    """Left-join transaction logs with session/device identity logs, ordered by TransactionDT.

    Reads fast ZSTD Parquet from `processed_dir` (falling back to untouched CSVs in `raw_dir`).
    """
    proc = Path(processed_dir)
    raw = Path(raw_dir)
    tx_cols = TRANSACTION_CORE_COLS if core_only else None
    id_cols = IDENTITY_CORE_COLS if core_only else None

    tx_pq = proc / "train_transaction.parquet"
    id_pq = proc / "train_identity.parquet"
    if tx_pq.exists() and id_pq.exists():
        tx = pd.read_parquet(tx_pq, columns=tx_cols)
        ident = pd.read_parquet(id_pq, columns=id_cols)
    else:
        tx = pd.read_csv(raw / "train_transaction.csv", usecols=tx_cols)
        ident = pd.read_csv(raw / "train_identity.csv", usecols=id_cols)
    df = tx.merge(ident, on="TransactionID", how="left")
    order = np.argsort(df["TransactionDT"].to_numpy(), kind="stable")
    return df.iloc[order].reset_index(drop=True)


def temporal_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> TemporalSplits:
    """Split a dataframe into chronological (train, val, test) slices with zero time overlap."""
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("train_ratio and val_ratio must be in (0, 1) and sum to < 1")

    order = np.argsort(df["TransactionDT"].to_numpy(), kind="stable")
    ordered = df.iloc[order].reset_index(drop=True)
    n = len(ordered)
    i_train = int(n * train_ratio)
    i_val = int(n * (train_ratio + val_ratio))

    return TemporalSplits(
        train=ordered.iloc[:i_train].reset_index(drop=True),
        val=ordered.iloc[i_train:i_val].reset_index(drop=True),
        test=ordered.iloc[i_val:].reset_index(drop=True),
    )
