"""Unified leak-free feature matrix builder combining all 4 Trust & Safety pillars."""

from __future__ import annotations

import numpy as np
import pandas as pd

from slotwatch.data.loader import TemporalSplits
from slotwatch.features.behavioral import build_behavioral_features
from slotwatch.features.graph import EntityGraphExtractor
from slotwatch.features.risk import DelayedRiskEncoder

CATEGORICAL_RAW_COLS: list[str] = [
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "id_12",
    "id_15",
    "id_16",
    "id_28",
    "id_29",
    "id_35",
    "id_36",
    "id_37",
    "id_38",
    *[f"M{i}" for i in range(1, 10)],
]

NUMERIC_RAW_COLS: list[str] = [
    "TransactionAmt",
    "dist1",
    "dist2",
    "id_01",
    "id_02",
    *[f"C{i}" for i in range(1, 15)],
    *[f"D{i}" for i in range(1, 16)],
]

# Human-readable reason-code descriptions for TreeSHAP attributions & Analyst Dashboard
FEATURE_DESCRIPTIONS: dict[str, str] = {
    "log_tx_amt": "Transaction amount (log scale)",
    "amt_fractional_cents": "Fractional cents (currency conversion / regional arbitrage)",
    "has_nonround_cents": "Non-round sub-cent amount (foreign currency conversion)",
    "amt_vs_card_prior_mean": "Amount spike vs card's prior average",
    "email_domain_mismatch": "Payer vs recipient email domain mismatch",
    "is_risky_email_domain": "Email domain on a hand-picked list (mainly anonymous.com)",
    "billing_foreign_region": "Non-domestic billing region (addr2 != 87)",
    "card_tx_count_1h": "Card velocity in past 1 hour",
    "card_tx_count_24h": "Card velocity in past 24 hours",
    "card_seconds_since_prev": "Seconds since previous transaction on card",
    "acct_tx_count_1h": "Account velocity in past 1 hour",
    "acct_tx_count_24h": "Account velocity in past 24 hours",
    "acct_seconds_since_prev": "Seconds since previous transaction on account",
    "device_tx_count_1h": "Device velocity in past 1 hour",
    "device_tx_count_24h": "Device velocity in past 24 hours",
    "device_seconds_since_prev": "Seconds since previous transaction on device",
    "has_identity_log": "Session/device telemetry present",
    "hour_of_day": "Hour of day (UTC circadian cycle)",
    "is_offpeak_utc_5_10": "Off-peak sleeping hours (05:00-10:00 UTC)",
    "graph_component_size": "Entity-ring connected component size",
    "graph_log_component_size": "Entity-ring cluster size (log)",
    "graph_shared_cards_on_device": "Distinct payment cards sharing this device",
    "graph_shared_devices_on_card": "Distinct devices sharing this payment card",
    "graph_is_generic_device": "Device fingerprint shared by very many accounts (generic)",
    "risk_component": "Past confirmed-fraud rate in the linked entity ring (label-delayed)",
    "risk_holder": "Past confirmed-fraud rate on this card + billing address (label-delayed)",
    "risk_card": "Past confirmed-fraud rate on this card BIN (label-delayed)",
    "risk_device": "Past confirmed-fraud rate on this device (label-delayed)",
    "hist_n_component": "Number of labeled past events in the entity ring",
    "hist_n_holder": "Number of labeled past events on this card + address",
    "hist_n_card": "Number of labeled past events on this card BIN",
    "hist_n_device": "Number of labeled past events on this device",
    "ProductCD": "Product / service line code",
    "card6": "Card funding type (credit vs debit)",
    "DeviceType": "Client device class (mobile vs desktop)",
    "id_15": "Device/IP novelty flag",
}


# Vesta's raw C / D / M columns are masked: only the column family is documented publicly
# (count-type, time-delta-type, match-type), so the descriptions deliberately say no more.
for _i in range(1, 15):
    FEATURE_DESCRIPTIONS[f"C{_i}"] = f"Vesta masked count-type feature C{_i} (exact meaning masked)"
for _i in range(1, 16):
    FEATURE_DESCRIPTIONS[f"D{_i}"] = f"Vesta masked time-delta-type feature D{_i} (exact meaning masked)"
for _i in range(1, 10):
    FEATURE_DESCRIPTIONS[f"M{_i}"] = f"Vesta masked match-type flag M{_i} (exact meaning masked)"
FEATURE_DESCRIPTIONS.update(
    {
        "P_emaildomain": "Payer email domain (category)",
        "R_emaildomain": "Recipient email domain (category)",
        "dist1": "Vesta distance feature dist1 (exact meaning masked)",
        "dist2": "Vesta distance feature dist2 (exact meaning masked)",
        "TransactionAmt": "Transaction amount",
        "card4": "Card network (category)",
        "id_12": "Identity check flag id_12 (category)",
    }
)


def build_feature_matrix(
    splits: TemporalSplits,
    max_device_accounts: int = 15,
    max_holder_accounts: int = 25,
    label_delay_days: float = 7.0,
    risk_prior_rate: float = 0.035,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, EntityGraphExtractor]:
    """Build leak-free feature matrices (X_train, X_val, X_test) and fitted Train graph.

    1. Causal behavioral velocity is computed on the chronological concatenation so a Val/Test
       transaction sees its real prior 1h/24h activity without ever seeing future transactions.
    2. Categorical vocabularies and the NetworkX entity graph + PriorRisk are fit strictly on
       `splits.train`.
    """
    n_tr = len(splits.train)
    n_va = len(splits.val)
    full = pd.concat([splits.train, splits.val, splits.test], ignore_index=True)

    beh_full = build_behavioral_features(full)

    graph_ext = EntityGraphExtractor(
        max_device_accounts=max_device_accounts,
        max_holder_accounts=max_holder_accounts,
    ).fit(splits.train)
    g_tr = graph_ext.transform(splits.train)
    g_va = graph_ext.transform(splits.val)
    g_te = graph_ext.transform(splits.test)
    g_full = pd.concat([g_tr, g_va, g_te], ignore_index=True)

    # Historical entity risk: TRAIN labels only, strictly earlier than each row and delayed by
    # `label_delay_days` (labels such as chargebacks arrive late). A row never sees its own label.
    risk_enc = DelayedRiskEncoder(
        delay_seconds=int(label_delay_days * 86_400), prior_rate=risk_prior_rate
    ).fit(
        splits.train["TransactionDT"].to_numpy(),
        splits.train["isFraud"].to_numpy(),
        graph_ext.entity_ids(splits.train),
    )
    risk_full = risk_enc.transform(full["TransactionDT"].to_numpy(), graph_ext.entity_ids(full))

    raw_part = pd.DataFrame(index=full.index)
    for col in NUMERIC_RAW_COLS:
        if col in full.columns:
            raw_part[col] = pd.to_numeric(full[col], errors="coerce").astype(np.float32)

    # Fit categorical integer mappings strictly on Train (unseen categories -> -1)
    for col in CATEGORICAL_RAW_COLS:
        if col in full.columns:
            tr_vals = splits.train[col].astype("string").fillna("missing").replace("", "missing")
            vocab = {v: i for i, v in enumerate(tr_vals.unique())}
            all_vals = full[col].astype("string").fillna("missing").replace("", "missing")
            raw_part[col] = all_vals.map(vocab).fillna(-1).astype(np.int32)

    X_full = pd.concat([beh_full, g_full, risk_full, raw_part], axis=1)
    X_tr = X_full.iloc[:n_tr].reset_index(drop=True)
    X_va = X_full.iloc[n_tr : n_tr + n_va].reset_index(drop=True)
    X_te = X_full.iloc[n_tr + n_va :].reset_index(drop=True)
    return X_tr, X_va, X_te, graph_ext
