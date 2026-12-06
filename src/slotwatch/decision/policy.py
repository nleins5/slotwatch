"""Three-tier action policy (ALLOW / CHALLENGE / SUSPEND) and its expected cost."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ALLOW, CHALLENGE, SUSPEND = 0, 1, 2
TIER_NAMES = {ALLOW: "ALLOW", CHALLENGE: "CHALLENGE", SUSPEND: "SUSPEND"}


@dataclass(frozen=True)
class Costs:
    """Business assumptions (NOT facts about any company); see configs/ieee_cis.yaml."""

    false_positive_suspend: float = 120.0
    false_positive_challenge: float = 2.5
    challenge_deterrence_rate: float = 0.75


def assign_tiers(score: np.ndarray, challenge_threshold: float, suspend_threshold: float) -> np.ndarray:
    if challenge_threshold > suspend_threshold:
        raise ValueError("challenge_threshold must be <= suspend_threshold")
    score = np.asarray(score)
    tiers = np.full(len(score), ALLOW, dtype=np.int8)
    tiers[score > challenge_threshold] = CHALLENGE
    tiers[score > suspend_threshold] = SUSPEND
    return tiers


def expected_cost(y: np.ndarray, amount: np.ndarray, tiers: np.ndarray, costs: Costs) -> dict[str, float]:
    """Expected dollar cost of a policy on labeled data.

    * missed fraud (ALLOW)            -> loses the full transaction amount
    * fraud under CHALLENGE           -> loses (1 - deterrence) of the amount
    * fraud under SUSPEND             -> loses nothing
    * clean user suspended / challenged -> fixed support / friction cost
    """
    y, amount, tiers = np.asarray(y), np.asarray(amount, dtype=np.float64), np.asarray(tiers)
    fraud = y == 1
    clean = ~fraud
    loss = (
        amount[fraud & (tiers == ALLOW)].sum()
        + (1.0 - costs.challenge_deterrence_rate) * amount[fraud & (tiers == CHALLENGE)].sum()
    )
    fp_cost = (
        costs.false_positive_suspend * float((clean & (tiers == SUSPEND)).sum())
        + costs.false_positive_challenge * float((clean & (tiers == CHALLENGE)).sum())
    )
    return {"fraud_loss": float(loss), "false_positive_cost": float(fp_cost), "total": float(loss + fp_cost)}
