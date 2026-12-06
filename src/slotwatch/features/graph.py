"""Multi-entity NetworkX graph for fraud-ring & shared-account detection (leak-free)."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

from slotwatch.features.behavioral import add_entity_keys


@dataclass
class RingSummary:
    component_id: int
    num_nodes: int
    num_accounts: int
    num_holders: int
    num_devices: int
    train_tx_count: int
    train_fraud_count: int
    train_fraud_rate: float


class EntityGraphExtractor:
    """Build an Account <-> CardHolder <-> Specific-Device graph on TRAIN only.

    Why dual supernode pruning?
      1. Raw `card1..card6` in IEEE-CIS is a bank BIN + card brand (shared by thousands of
         unrelated customers of the same bank). Linking on `card_uid + addr1` (`holder_uid`)
         and pruning holders with > `max_holder_accounts` avoids bank-BIN hairballs.
      2. Generic browser/OS strings (e.g. `Windows|Windows 10|chrome 65.0|1920x1080`) are
         pruned above `max_device_accounts`, isolating genuinely shared devices/emulators.

    Labels are NOT used to build graph features. Topology is fit on `train_df` only and
    Validation/Test rows are projected onto that frozen graph. Historical risk of an entity or
    ring is computed separately by `DelayedRiskEncoder` (past-only, label-delayed), which is
    what prevents a training row from seeing its own label.
    """

    def __init__(
        self,
        max_device_accounts: int = 15,
        max_holder_accounts: int = 25,
    ) -> None:
        self.max_device_accounts = max_device_accounts
        self.max_holder_accounts = max_holder_accounts
        self.graph: nx.Graph = nx.Graph()
        self._comp_id: dict[str, int] = {}
        self._comp_size: dict[int, int] = {}
        self._device_holder_deg: dict[str, int] = {}
        self._holder_device_deg: dict[str, int] = {}
        self._pruned_devices: set[str] = set()
        self._pruned_holders: set[str] = set()

    @staticmethod
    def _holder_series(keyed: pd.DataFrame) -> pd.Series:
        addr1 = keyed["addr1"].astype("string").fillna("missing").replace("", "missing")
        return (keyed["card_uid"] + "|" + addr1).astype(str)

    def fit(self, train_df: pd.DataFrame) -> "EntityGraphExtractor":
        keyed = add_entity_keys(train_df)
        holders_raw = self._holder_series(keyed)
        y = keyed["isFraud"].to_numpy(dtype=np.float64)

        # Prune generic device strings and bank-wide BIN+missing-address supernodes
        has_dev = keyed["device_fp"] != "no_device"
        dev_acct_counts = keyed.loc[has_dev].groupby("device_fp")["account_uid"].nunique()
        self._pruned_devices = set(
            dev_acct_counts[dev_acct_counts > self.max_device_accounts].index
        )

        holder_acct_counts = pd.DataFrame(
            {"h": holders_raw, "a": keyed["account_uid"]}
        ).groupby("h")["a"].nunique()
        self._pruned_holders = set(
            holder_acct_counts[holder_acct_counts > self.max_holder_accounts].index
        )

        g = nx.Graph()
        accts = ("acct:" + keyed["account_uid"]).to_numpy()
        holders = ("hold:" + holders_raw).to_numpy()
        raw_devs = keyed["device_fp"].to_numpy()

        for a in np.unique(accts):
            g.add_node(a, kind="account")

        # Link Account <-> CardHolder (only when billing addr1 is actually present and not a supernode)
        has_addr = keyed["addr1"].notna().to_numpy()
        keep_h = has_addr & (~holders_raw.isin(self._pruned_holders).to_numpy())
        if keep_h.any():
            ah_pairs = pd.DataFrame({"a": accts[keep_h], "h": holders[keep_h]}).drop_duplicates()
            for a, h in zip(ah_pairs["a"], ah_pairs["h"]):
                g.add_node(h, kind="holder")
                g.add_edge(a, h, relation="uses_holder")

        # Link Account <-> Specific-Device (and CardHolder <-> Specific-Device)
        keep_d = (raw_devs != "no_device") & (~pd.Series(raw_devs).isin(self._pruned_devices).to_numpy())
        if keep_d.any():
            devs = ("dev:" + pd.Series(raw_devs[keep_d]).astype(str)).to_numpy()
            ad_pairs = pd.DataFrame({"a": accts[keep_d], "d": devs}).drop_duplicates()
            for a, d in zip(ad_pairs["a"], ad_pairs["d"]):
                g.add_node(d, kind="device")
                g.add_edge(a, d, relation="uses_device")

            both = keep_d & keep_h
            if both.any():
                hd_devs = ("dev:" + pd.Series(raw_devs[both]).astype(str)).to_numpy()
                hd_pairs = pd.DataFrame({"h": holders[both], "d": hd_devs}).drop_duplicates()
                for h, d in zip(hd_pairs["h"], hd_pairs["d"]):
                    g.add_edge(h, d, relation="holder_on_device")

        self.graph = g

        for node, data in g.nodes(data=True):
            kind = data.get("kind")
            if kind == "device":
                self._device_holder_deg[node] = sum(
                    1 for nb in g.neighbors(node) if g.nodes[nb].get("kind") == "account"
                )
            elif kind == "holder":
                self._holder_device_deg[node] = sum(
                    1 for nb in g.neighbors(node) if g.nodes[nb].get("kind") == "device"
                )

        for cid, comp in enumerate(nx.connected_components(g)):
            self._comp_size[cid] = len(comp)
            for n in comp:
                self._comp_id[n] = cid

        return self

    def _node_names(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        keyed = add_entity_keys(df)
        holders = "hold:" + self._holder_series(keyed)
        accts = "acct:" + keyed["account_uid"]
        devs = pd.Series(
            np.where(keyed["device_fp"] == "no_device", "", "dev:" + keyed["device_fp"]),
            index=df.index,
        )
        return keyed, accts, holders, devs

    def _component_ids(self, accts: pd.Series, holders: pd.Series, devs: pd.Series) -> pd.Series:
        return accts.map(self._comp_id).fillna(holders.map(self._comp_id)).fillna(devs.map(self._comp_id))

    def entity_ids(self, df: pd.DataFrame) -> dict[str, pd.Series]:
        """Entity identifiers for `DelayedRiskEncoder` (NaN = missing or not usable)."""
        keyed, accts, holders, devs = self._node_names(df)
        cid = self._component_ids(accts, holders, devs)
        holder_ok = keyed["addr1"].notna() & ~self._holder_series(keyed).isin(self._pruned_holders)
        device_ok = (keyed["device_fp"] != "no_device") & ~keyed["device_fp"].isin(self._pruned_devices)
        return {
            "component": cid.astype("object"),
            "holder": holders.where(holder_ok),
            "card": keyed["card_uid"],
            "device": devs.where(device_ok),
        }

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Label-free graph structure features, projected onto the frozen Train graph."""
        keyed, accts, holders, devs = self._node_names(df)
        cid = self._component_ids(accts, holders, devs)

        comp_size = cid.map(self._comp_size).fillna(1).to_numpy(dtype=np.float32)
        accts_on_dev = devs.map(self._device_holder_deg).fillna(0).to_numpy(dtype=np.float32)
        devs_on_holder = holders.map(self._holder_device_deg).fillna(0).to_numpy(dtype=np.float32)
        is_generic_dev = keyed["device_fp"].isin(self._pruned_devices).to_numpy(dtype=np.float32)

        out = pd.DataFrame(index=df.index)
        out["graph_component_size"] = comp_size
        out["graph_log_component_size"] = np.log1p(comp_size).astype(np.float32)
        out["graph_shared_cards_on_device"] = accts_on_dev  # distinct ACCOUNTS linked to the device
        out["graph_shared_devices_on_card"] = devs_on_holder
        out["graph_is_generic_device"] = is_generic_dev
        return out

    def top_fraud_rings(
        self,
        train_df: pd.DataFrame,
        min_accounts: int = 4,
        min_fraud_rate: float = 0.25,
        top_n: int = 10,
    ) -> list[RingSummary]:
        """Return high-density multi-account fraud rings discovered in Train."""
        keyed = add_entity_keys(train_df)
        accts = "acct:" + keyed["account_uid"]
        acct_stats = (
            pd.DataFrame({"a": accts, "y": keyed["isFraud"].to_numpy(dtype=int)})
            .groupby("a")["y"]
            .agg(["count", "sum"])
        )
        cnt_map = acct_stats["count"].to_dict()
        sum_map = acct_stats["sum"].to_dict()

        rings: list[RingSummary] = []
        for cid, comp in enumerate(nx.connected_components(self.graph)):
            n_accts = sum(1 for n in comp if self.graph.nodes[n].get("kind") == "account")
            if n_accts < min_accounts:
                continue
            n_hold = sum(1 for n in comp if self.graph.nodes[n].get("kind") == "holder")
            n_devs = sum(1 for n in comp if self.graph.nodes[n].get("kind") == "device")
            tx_cnt = sum(int(cnt_map.get(n, 0)) for n in comp)
            fr_cnt = sum(int(sum_map.get(n, 0)) for n in comp)
            if tx_cnt == 0 or (fr_cnt / tx_cnt) < min_fraud_rate:
                continue
            rings.append(
                RingSummary(
                    component_id=cid,
                    num_nodes=len(comp),
                    num_accounts=n_accts,
                    num_holders=n_hold,
                    num_devices=n_devs,
                    train_tx_count=tx_cnt,
                    train_fraud_count=fr_cnt,
                    train_fraud_rate=fr_cnt / tx_cnt,
                )
            )
        rings.sort(key=lambda r: (r.train_fraud_count, r.train_fraud_rate), reverse=True)
        return rings[:top_n]
