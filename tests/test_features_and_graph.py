"""Unit tests proving zero future leakage in behavioral velocity & NetworkX graph features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from slotwatch.data.loader import TemporalSplits
from slotwatch.features import EntityGraphExtractor, build_behavioral_features, build_feature_matrix


def _toy_transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5, 6],
            "TransactionDT": [1000, 1200, 2000, 90_000, 90_100, 95_000],
            "TransactionAmt": [10.0, 20.457, 30.0, 100.0, 50.0, 25.0],
            "isFraud": [1, 1, 0, 0, 1, 0],
            "ProductCD": ["C", "C", "W", "W", "C", "W"],
            "card1": [111, 222, 333, 111, 222, 444],
            "card2": [10, 20, 30, 10, 20, 40],
            "card3": [150, 150, 150, 150, 150, 150],
            "card4": ["visa", "visa", "mastercard", "visa", "visa", "visa"],
            "card5": [226, 226, 102, 226, 226, 226],
            "card6": ["credit", "credit", "debit", "credit", "credit", "debit"],
            "addr1": [100, 200, 300, 100, 200, 400],
            "addr2": [60.0, 87.0, 87.0, 60.0, 87.0, 87.0],
            "dist1": [5.0, np.nan, 12.0, 5.0, np.nan, 3.0],
            "dist2": [np.nan] * 6,
            "P_emaildomain": ["gmail.com", "anonymous.com", "yahoo.com", "gmail.com", "anonymous.com", "gmail.com"],
            "R_emaildomain": ["outlook.com", "anonymous.com", "", "gmail.com", "gmail.com", "gmail.com"],
            "DeviceType": ["mobile", "mobile", "desktop", "mobile", "mobile", "desktop"],
            "DeviceInfo": ["Pixel4", "Pixel4", "WinPC", "Pixel4", "Pixel4", "Mac"],
            "id_01": [-5.0] * 6,
            "id_02": [10000.0] * 6,
            "id_12": ["Found"] * 6,
            "id_15": ["Found", "Found", "New", "Found", "Found", "New"],
            "id_16": ["Found"] * 6,
            "id_28": ["Found"] * 6,
            "id_29": ["Found"] * 6,
            "id_30": ["Android 11", "Android 11", "Windows 10", "Android 11", "Android 11", "Mac OS X"],
            "id_31": ["chrome", "chrome", "chrome", "chrome", "chrome", "safari"],
            "id_33": ["1080x2400", "1080x2400", "1920x1080", "1080x2400", "1080x2400", "2560x1600"],
            "id_35": ["T"] * 6,
            "id_36": ["F"] * 6,
            "id_37": ["T"] * 6,
            "id_38": ["T"] * 6,
        }
    )


def test_behavioral_velocity_never_sees_future_rows() -> None:
    df = _toy_transactions()
    full_feats = build_behavioral_features(df)
    prefix_feats = build_behavioral_features(df.iloc[:4].copy())

    # Truncating future rows (4, 5) must NOT change a single value on rows 0..3
    pd.testing.assert_frame_equal(full_feats.iloc[:4], prefix_feats)

    # Card 111 appears at t=1000 and t=90_000 (delta = 89_000s > 24h = 86_400s)
    assert full_feats.loc[0, "card_tx_count_24h"] == 0
    assert full_feats.loc[3, "card_tx_count_24h"] == 0
    assert full_feats.loc[3, "card_seconds_since_prev"] == pytest.approx(89_000.0)

    # Device Pixel4 is shared by card 111 (t=1000) and card 222 (t=1200) -> 200s apart!
    assert full_feats.loc[1, "device_tx_count_1h"] == 1
    assert full_feats.loc[1, "device_seconds_since_prev"] == pytest.approx(200.0)


def test_behavioral_rejects_unsorted_timestamps() -> None:
    df = _toy_transactions().iloc[[1, 0, 2]].reset_index(drop=True)
    with pytest.raises(ValueError):
        build_behavioral_features(df)


def test_graph_extractor_links_shared_device_ring_and_prunes_supernodes() -> None:
    df = _toy_transactions()
    # Cards 111 and 222 share specific device Pixel4 -> merged into 1 fraud ring of 2 accounts + 2 cards + 1 device = 5 nodes
    ext = EntityGraphExtractor(max_device_accounts=5).fit(df.iloc[:4])
    g_feats = ext.transform(df)
    assert g_feats.loc[0, "graph_component_size"] == 5.0
    assert g_feats.loc[1, "graph_component_size"] == 5.0
    assert g_feats.loc[0, "graph_shared_cards_on_device"] == 2.0

    # If max_device_accounts=1, Pixel4 (used by 2 accounts) is pruned as a generic supernode
    pruned_ext = EntityGraphExtractor(max_device_accounts=1).fit(df.iloc[:4])
    p_feats = pruned_ext.transform(df)
    assert p_feats.loc[0, "graph_is_generic_device"] == 1.0
    assert p_feats.loc[0, "graph_component_size"] == 2.0  # only account <-> own card


def test_feature_matrix_is_100_percent_immune_to_val_and_test_labels() -> None:
    df = _toy_transactions()
    splits_a = TemporalSplits(train=df.iloc[:3].copy(), val=df.iloc[3:5].copy(), test=df.iloc[5:].copy())

    val_flipped = df.iloc[3:5].copy()
    val_flipped["isFraud"] = 1 - val_flipped["isFraud"]
    test_flipped = df.iloc[5:].copy()
    test_flipped["isFraud"] = 1 - test_flipped["isFraud"]
    splits_b = TemporalSplits(train=df.iloc[:3].copy(), val=val_flipped, test=test_flipped)

    X_tr_a, X_va_a, X_te_a, _ = build_feature_matrix(splits_a)
    X_tr_b, X_va_b, X_te_b, _ = build_feature_matrix(splits_b)

    pd.testing.assert_frame_equal(X_tr_a, X_tr_b)
    pd.testing.assert_frame_equal(X_va_a, X_va_b)
    pd.testing.assert_frame_equal(X_te_a, X_te_b)
