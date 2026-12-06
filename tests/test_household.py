"""Tests for the simulated family-plan resale module."""

import numpy as np
import pandas as pd

from slotwatch.household.detector import (
    Dataset, LadderAssumptions, make_dataset, run_ladder, split_by_component,
)
from slotwatch.household.features import ALL_FEATURES, FAMILIES, build_group_features, operator_components
from slotwatch.household.simulator import SimConfig, simulate

SMALL = dict(n_groups=1500, resale_rate=0.08)


def test_simulation_is_deterministic_and_has_expected_mix():
    a = simulate(SimConfig(seed=3, **SMALL))
    b = simulate(SimConfig(seed=3, **SMALL))
    pd.testing.assert_frame_equal(a.groups, b.groups)
    assert a.groups["truth_resale"].mean() == 0.08
    assert {"nuclear", "marketplace", "farmed"} <= set(a.groups["truth_type"])
    assert a.members.groupby("group_id")["is_manager"].sum().eq(1).all()  # exactly one manager each


def test_features_cover_every_family_and_never_look_at_truth():
    data = simulate(SimConfig(seed=1, **SMALL))
    f1 = build_group_features(data)
    assert set(ALL_FEATURES) <= set(f1.columns)
    assert len(ALL_FEATURES) == len({c for cols in FAMILIES.values() for c in cols})
    scrambled = simulate(SimConfig(seed=1, **SMALL))
    rng = np.random.default_rng(0)
    for col in ("truth_resale", "truth_type", "truth_operator", "truth_spoof_share"):
        scrambled.groups[col] = rng.permutation(scrambled.groups[col].to_numpy())
    f2 = build_group_features(scrambled)
    pd.testing.assert_frame_equal(f1, f2)  # features are identical => no label leakage


def test_shared_card_links_groups_into_one_component():
    data = simulate(SimConfig(seed=2, **SMALL))
    comp = operator_components(data.members, data.groups)
    g = data.groups
    for _, same_card in g.groupby("instrument_id"):
        assert comp[same_card["group_id"]].nunique() == 1


def test_split_keeps_seller_rings_together():
    ds = make_dataset(1500, 0.0, 5, resale_rate=0.08)
    tr, va = split_by_component(ds, 0.3, 0)
    assert not set(ds.component[tr]) & set(ds.component[va])
    assert len(tr) + len(va) == len(ds.y)


def test_exact_network_check_is_weakened_by_home_router_tunnels():
    def share(evasion):
        d = make_dataset(2500, evasion, 7, resale_rate=0.10, tunnel_flag=0.0)
        market = d.truth_type == "marketplace"
        return d.X.loc[market, "frac_members_at_group_home"].mean()
    assert share(1.0) > share(0.0) + 0.2


def test_ladder_pauses_immediately_above_suspend_and_spares_verified_honest():
    score = np.array([0.9, 0.5, 0.5, 0.1])
    types = np.array(["marketplace", "nuclear", "remote_relative", "nuclear"])
    spoof = np.zeros(4)
    always = LadderAssumptions(honest_verify_pass={"nuclear": 1.0, "remote_relative": 0.0})
    out = run_ladder(score, types, spoof, t_challenge=0.3, t_suspend=0.8, rng=np.random.default_rng(0), a=always)
    assert out["marketplace"]["paused"] == 1.0
    assert out["nuclear"]["paused"] == 0.0 and out["nuclear"]["warned_then_cleared"] == 0.5
    assert out["remote_relative"]["paused"] == 1.0
