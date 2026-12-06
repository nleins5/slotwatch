"""Transparent hand-weighted rule baseline (weights fixed a priori, never tuned on any split)."""

from __future__ import annotations

import numpy as np
import pandas as pd

RULE_WEIGHTS: dict[str, float] = {
    "digital_service_product": 2.0,  # ProductCD == "C"
    "credit_card": 1.0,  # card6 == "credit"
    "mobile_device": 1.0,  # DeviceType == "mobile"
    "offpeak_hours": 1.0,  # 05:00-10:00 UTC
    "email_mismatch": 1.0,
    "risky_email_domain": 1.0,
    "foreign_billing_region": 0.5,
    "device_burst": 1.5,  # >= 3 prior transactions on the device in the last hour
    "card_burst": 1.5,  # >= 3 prior transactions on the card in the last hour
}


def rule_score(raw: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """Sum of fixed rule points. `raw` = original columns, `X` = engineered features (same rows)."""
    w = RULE_WEIGHTS
    score = np.zeros(len(raw), dtype=np.float64)
    score += w["digital_service_product"] * (raw["ProductCD"].to_numpy() == "C")
    score += w["credit_card"] * (raw["card6"].to_numpy() == "credit")
    score += w["mobile_device"] * (raw["DeviceType"].to_numpy() == "mobile")
    score += w["offpeak_hours"] * X["is_offpeak_utc_5_10"].to_numpy()
    score += w["email_mismatch"] * X["email_domain_mismatch"].to_numpy()
    score += w["risky_email_domain"] * X["is_risky_email_domain"].to_numpy()
    score += w["foreign_billing_region"] * X["billing_foreign_region"].to_numpy()
    score += w["device_burst"] * (X["device_tx_count_1h"].to_numpy() >= 3)
    score += w["card_burst"] * (X["card_tx_count_1h"].to_numpy() >= 3)
    # Tiny deterministic tie-break from the amount keeps thresholds well-defined at FPR budgets.
    return score + 1e-6 * X["log_tx_amt"].to_numpy()
