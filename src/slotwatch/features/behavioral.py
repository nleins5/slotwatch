"""Causal (strictly past-only) behavioral, payment, and session velocity features."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _clean_str(series: pd.Series, missing: str = "missing") -> pd.Series:
    return series.astype("string").fillna(missing).replace("", missing)


def add_entity_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Attach composite entity identifiers for payment cards, accounts, and devices."""
    out = df.copy()
    c1 = _clean_str(out["card1"])
    c2 = _clean_str(out["card2"])
    c3 = _clean_str(out["card3"])
    c4 = _clean_str(out["card4"])
    c5 = _clean_str(out["card5"])
    c6 = _clean_str(out["card6"])
    addr1 = _clean_str(out["addr1"])
    p_email = _clean_str(out["P_emaildomain"])

    out["card_uid"] = (c1 + "|" + c2 + "|" + c3 + "|" + c4 + "|" + c5 + "|" + c6).astype(str)
    out["account_uid"] = (out["card_uid"] + "|" + addr1 + "|" + p_email).astype(str)

    dev_info = _clean_str(out["DeviceInfo"], "")
    os_ver = _clean_str(out["id_30"], "")
    browser = _clean_str(out["id_31"], "")
    screen = _clean_str(out["id_33"], "")
    raw_dev = (dev_info + "|" + os_ver + "|" + browser + "|" + screen).astype(str)
    out["device_fp"] = np.where(raw_dev == "|||", "no_device", raw_dev)
    return out


def _sliding_window_counts_and_stats(
    entity_codes: np.ndarray,
    timestamps: np.ndarray,
    amounts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly past-only per-entity 1h count, 24h count, delta_t, and prior expanding mean.

    Assumes rows are already ordered chronologically (non-decreasing `timestamps`).
    Runs in O(N) total across all entities by sorting once by (entity_code, position).
    """
    n = len(entity_codes)
    cnt_1h = np.zeros(n, dtype=np.int32)
    cnt_24h = np.zeros(n, dtype=np.int32)
    delta_t = np.full(n, -1.0, dtype=np.float32)
    prior_mean_amt = np.full(n, np.nan, dtype=np.float32)

    valid_mask = entity_codes >= 0
    valid_idx = np.flatnonzero(valid_mask)
    if len(valid_idx) == 0:
        return cnt_1h, cnt_24h, delta_t, prior_mean_amt

    # Stable sort by entity code preserves chronological order within each entity
    sub_codes = entity_codes[valid_idx]
    order = np.argsort(sub_codes, kind="stable")
    sorted_idx = valid_idx[order]
    sorted_codes = sub_codes[order]
    sorted_t = timestamps[sorted_idx]
    sorted_amt = amounts[sorted_idx]

    boundaries = np.flatnonzero(np.r_[True, sorted_codes[1:] != sorted_codes[:-1], True])

    for b_i in range(len(boundaries) - 1):
        start, end = int(boundaries[b_i]), int(boundaries[b_i + 1])
        length = end - start
        if length <= 1:
            continue

        t_grp = sorted_t[start:end]
        a_grp = sorted_amt[start:end]
        orig_pos = sorted_idx[start:end]

        left_1h = 0
        left_24h = 0
        running_sum = float(a_grp[0])

        for j in range(1, length):
            tj = t_grp[j]
            while t_grp[left_1h] < tj - 3600:
                left_1h += 1
            while t_grp[left_24h] < tj - 86400:
                left_24h += 1

            pos = orig_pos[j]
            cnt_1h[pos] = j - left_1h
            cnt_24h[pos] = j - left_24h
            delta_t[pos] = float(tj - t_grp[j - 1])
            prior_mean_amt[pos] = running_sum / j
            running_sum += float(a_grp[j])

    return cnt_1h, cnt_24h, delta_t, prior_mean_amt


def build_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly chronological payment, session, circadian, and velocity features.

    Input `df` must be sorted in non-decreasing order of `TransactionDT`.
    No future row ever influences an earlier row.
    """
    t = df["TransactionDT"].to_numpy(dtype=np.int64)
    if len(t) > 1 and np.any(t[1:] < t[:-1]):
        raise ValueError("build_behavioral_features requires rows ordered by TransactionDT")

    keyed = add_entity_keys(df)
    amt = keyed["TransactionAmt"].to_numpy(dtype=np.float64)

    card_codes = pd.factorize(keyed["card_uid"])[0]
    acct_codes = pd.factorize(keyed["account_uid"])[0]
    dev_codes = np.where(
        keyed["device_fp"].to_numpy() == "no_device",
        -1,
        pd.factorize(keyed["device_fp"])[0],
    )

    c_1h, c_24h, c_dt, c_mean = _sliding_window_counts_and_stats(card_codes, t, amt)
    a_1h, a_24h, a_dt, _ = _sliding_window_counts_and_stats(acct_codes, t, amt)
    d_1h, d_24h, d_dt, _ = _sliding_window_counts_and_stats(dev_codes, t, amt)

    hour = (t // 3600) % 24
    rad = 2.0 * np.pi * hour / 24.0
    cents = np.round(amt - np.floor(amt), 4)

    p_em = _clean_str(keyed["P_emaildomain"], "")
    r_em = _clean_str(keyed["R_emaildomain"], "")
    both_em = (p_em != "") & (r_em != "")
    email_mismatch = (both_em & (p_em != r_em)).astype(np.float32)

    anon_domains = {"anonymous.com", "mail.com", "protonmail.com", "outlook.es", "outlook.com"}
    is_risky_email = (p_em.isin(anon_domains) | r_em.isin(anon_domains)).astype(np.float32)

    feats = pd.DataFrame(index=df.index)
    # 1. Payment & Billing signals
    feats["log_tx_amt"] = np.log1p(np.maximum(amt, 0.0)).astype(np.float32)
    feats["amt_fractional_cents"] = cents.astype(np.float32)
    feats["has_nonround_cents"] = ((cents > 0.001) & (np.abs(cents * 100 - np.round(cents * 100)) > 0.01)).astype(np.float32)
    feats["amt_vs_card_prior_mean"] = (amt / np.where(np.isnan(c_mean) | (c_mean <= 0), amt, c_mean)).astype(np.float32)
    feats["email_domain_mismatch"] = email_mismatch.to_numpy(dtype=np.float32)
    feats["is_risky_email_domain"] = is_risky_email.to_numpy(dtype=np.float32)
    feats["billing_foreign_region"] = ((keyed["addr2"].notna()) & (keyed["addr2"] != 87.0)).astype(np.float32)

    # 2. Session & Velocity signals (strictly past-only)
    feats["card_tx_count_1h"] = c_1h
    feats["card_tx_count_24h"] = c_24h
    feats["card_seconds_since_prev"] = c_dt
    feats["acct_tx_count_1h"] = a_1h
    feats["acct_tx_count_24h"] = a_24h
    feats["acct_seconds_since_prev"] = a_dt
    feats["device_tx_count_1h"] = d_1h
    feats["device_tx_count_24h"] = d_24h
    feats["device_seconds_since_prev"] = d_dt
    feats["has_identity_log"] = (keyed["device_fp"] != "no_device").astype(np.float32)

    # 3. Circadian Usage Rhythm
    feats["hour_of_day"] = hour.astype(np.float32)
    feats["hour_sin"] = np.sin(rad).astype(np.float32)
    feats["hour_cos"] = np.cos(rad).astype(np.float32)
    feats["is_offpeak_utc_5_10"] = ((hour >= 5) & (hour <= 10)).astype(np.float32)

    return feats
