"""Tests proving the entity-risk feature never sees a row's own label, nor labels that arrive late."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from slotwatch.features.risk import DelayedRiskEncoder

DAY = 86_400


def _fit(delay_days: float = 7.0, m: float = 5.0, prior: float = 0.5) -> DelayedRiskEncoder:
    # Entity "A" has three labeled train events: day 0 (fraud), day 10 (clean), day 20 (fraud)
    times = np.array([0, 10, 20]) * DAY
    y = np.array([1, 0, 1])
    ids = np.array(["A", "A", "A"], dtype=object)
    return DelayedRiskEncoder(delay_seconds=int(delay_days * DAY), smoothing_m=m, prior_rate=prior).fit(times, y, {"e": ids})


def test_row_never_sees_its_own_label_and_respects_delay() -> None:
    enc = _fit(delay_days=7)
    # a label is usable only once time_i + 7d < t:  day 0 -> t > 7,  day 10 -> t > 17,  day 20 -> t > 27
    q_times = np.array([0, 8, 18, 30]) * DAY
    out = enc.transform(q_times, {"e": np.array(["A"] * 4, dtype=object)})
    n = out["hist_n_e"].to_numpy()
    # known = train events with time + 7d < t
    assert n.tolist() == [0.0, 1.0, 2.0, 3.0]
    # day 8 sees only the day-0 fraud (day 10 is in the future)
    assert out.loc[1, "risk_e"] == pytest.approx((1 + 5 * 0.5) / (1 + 5))  # one fraud seen
    assert out.loc[2, "risk_e"] == pytest.approx((1 + 5 * 0.5) / (2 + 5))  # fraud + clean seen
    assert out.loc[0, "risk_e"] == pytest.approx(0.5)  # nothing known yet -> the fixed prior


def test_flipping_a_rows_own_label_does_not_change_its_own_feature() -> None:
    times = np.arange(6) * DAY
    ids = np.array(["A"] * 6, dtype=object)
    y1 = np.array([0, 1, 0, 1, 0, 1])
    y2 = y1.copy()
    y2[3] = 1 - y2[3]
    for delay in (0.0, 2.0):
        a = DelayedRiskEncoder(int(delay * DAY), prior_rate=0.3).fit(times, y1, {"e": ids}).transform(times, {"e": ids})
        b = DelayedRiskEncoder(int(delay * DAY), prior_rate=0.3).fit(times, y2, {"e": ids}).transform(times, {"e": ids})
        # rows 0..3 depend only on labels strictly before them: row 3's own flip is invisible,
        # and rows at or before it are unchanged
        assert a.loc[:3, "hist_n_e"].tolist() == b.loc[:3, "hist_n_e"].tolist()
        assert a.loc[:3, "risk_e"].tolist() == b.loc[:3, "risk_e"].tolist()


def test_unknown_or_missing_entities_fall_back_to_the_base_rate() -> None:
    enc = _fit()
    out = enc.transform(
        np.array([30 * DAY, 30 * DAY]),
        {"e": np.array(["never_seen", None], dtype=object)},
    )
    assert out["hist_n_e"].tolist() == [0.0, 0.0]
    assert out["risk_e"].tolist() == pytest.approx([enc.base_rate] * 2)


def test_bad_arguments_are_rejected() -> None:
    with pytest.raises(ValueError):
        DelayedRiskEncoder(delay_seconds=-1)
    with pytest.raises(ValueError):
        DelayedRiskEncoder(prior_rate=0.0)
