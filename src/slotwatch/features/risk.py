"""Past-only, label-delayed Empirical-Bayes risk per entity (no self-label leakage).

Why this exists
---------------
A naive "historical fraud rate of this card/ring" computed over the whole training split
includes the row's OWN label for training rows. A model then learns to read the label from
that feature on train, and collapses on validation/test where the label is not there.

Rule used here, for a query row at time t on entity e:

    known labels = TRAIN rows of e with  time_i + delay < t

* strictly earlier than the query, so a row never sees its own label;
* `delay` models label latency: confirmed fraud (e.g. chargebacks) arrives days or weeks
  after the transaction, so a label cannot be used the instant the transaction happens;
* only TRAIN labels are ever used, never validation/test labels.

The smoothed estimate is (fraud + m * p0) / (n + m). `p0` is a FIXED prior passed in by the
caller (default 0.035), not computed from the labels: a prior averaged over all train labels
would make every row's feature depend slightly on its own label and on future labels.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

_TIME_BITS = 33  # time offsets are in seconds: 2**33 s is ~272 years, ample headroom


class DelayedRiskEncoder:
    def __init__(
        self,
        delay_seconds: int = 7 * 86_400,
        smoothing_m: float = 5.0,
        prior_rate: float = 0.035,
    ) -> None:
        if delay_seconds < 0:
            raise ValueError("delay_seconds must be >= 0")
        if not 0.0 < prior_rate < 1.0:
            raise ValueError("prior_rate must be in (0, 1)")
        self.delay = int(delay_seconds)
        self.m = float(smoothing_m)
        self.base_rate = float(prior_rate)
        self._tmin = 0
        self._tables: dict[str, tuple[pd.Index, np.ndarray, np.ndarray]] = {}

    def fit(
        self,
        times: np.ndarray,
        y: np.ndarray,
        entities: Mapping[str, pd.Series | np.ndarray],
    ) -> "DelayedRiskEncoder":
        times = np.asarray(times, dtype=np.int64)
        y = np.asarray(y, dtype=np.float64)
        self._tmin = int(times.min()) if len(times) else 0
        self._tables = {}
        for name, ids in entities.items():
            ids = pd.Series(np.asarray(ids, dtype=object))
            ok = ids.notna().to_numpy()
            codes, uniques = pd.factorize(ids[ok])
            key = (codes.astype(np.int64) << _TIME_BITS) | (times[ok] - self._tmin)
            order = np.argsort(key, kind="stable")
            cum = np.concatenate([[0.0], np.cumsum(y[ok][order])])
            self._tables[name] = (pd.Index(uniques), key[order], cum)
        return self

    def transform(
        self,
        times: np.ndarray,
        entities: Mapping[str, pd.Series | np.ndarray],
    ) -> pd.DataFrame:
        times = np.asarray(times, dtype=np.int64)
        out: dict[str, np.ndarray] = {}
        for name, (index, key, cum) in self._tables.items():
            ids = pd.Series(np.asarray(entities[name], dtype=object))
            codes = index.get_indexer(ids)  # -1 = entity never seen in train (or missing)
            known = codes >= 0
            base = np.where(known, codes, 0).astype(np.int64) << _TIME_BITS
            start = np.searchsorted(key, base, side="left")
            offset = times - self.delay - self._tmin
            usable = known & (offset >= 0)
            end = np.where(
                usable,
                np.searchsorted(key, base | np.clip(offset, 0, None), side="left"),
                start,
            )
            n = (end - start).astype(np.float64)
            fraud = cum[end] - cum[start]
            out[f"risk_{name}"] = ((fraud + self.m * self.base_rate) / (n + self.m)).astype(np.float32)
            out[f"hist_n_{name}"] = n.astype(np.float32)
        return pd.DataFrame(out)
