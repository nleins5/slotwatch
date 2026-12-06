"""Group-level detection signals computed from raw events (never from ground-truth columns).

Every feature belongs to one *signal family*. Families matter because the study asks:
"which signals survive when sellers adapt?"
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from slotwatch.household.simulator import (
    CELLS_PER_CITY, CITIES_PER_COUNTRY, WINDOW_DAYS, SimData,
)

FAMILIES: dict[str, list[str]] = {
    # What Google publicly says it requires: <=6 members, same country (account setting).
    "policy_literal": ["n_current_members", "n_account_countries"],
    # "Do members live in the same CITY as the manager?" (what a coarse IP-geolocation check sees)
    "geo_city": ["frac_members_same_city", "n_member_cities", "frac_checkins_foreign_country"],
    # "Do members sleep on the SAME HOME NETWORK as the manager?" (household verification)
    "geo_cell": ["frac_members_at_group_home", "mean_night_share_home", "median_dist_km",
                 "max_dist_km", "frac_members_no_night_data", "manager_activity_share"],
    # How the membership behaves over time: fast joins, 30-day tenancies, constant replacement.
    "dynamics": ["left_frac", "median_tenure_days", "median_invite_hours", "frac_invite_lt_6h",
                 "frac_joins_clustered", "n_departures"],
    # Account / device / network hygiene.
    "account_device": ["median_account_age_days", "frac_young_accounts", "manager_account_age_days",
                       "frac_members_shared_device", "max_device_groups", "proxy_share"],
    # Seller rings: groups linked through shared payment cards and devices.
    "operator_graph": ["instrument_managers", "component_groups"],
}
ALL_FEATURES = [c for cols in FAMILIES.values() for c in cols]

DESCRIPTIONS = {
    "n_current_members": "number of current members",
    "n_account_countries": "members' accounts registered in more than one country",
    "frac_members_same_city": "share of members whose night-time city equals the manager's city",
    "n_member_cities": "number of different cities members sleep in",
    "frac_checkins_foreign_country": "share of member check-ins from a country other than the account's",
    "frac_members_at_group_home": "share of members whose night-time home network equals the group's",
    "mean_night_share_home": "average share of members' night check-ins on the group's home network",
    "median_dist_km": "median distance (km) between members' homes and the manager's home",
    "max_dist_km": "largest distance (km) between a member's home and the manager's home",
    "frac_members_no_night_data": "share of members with no usable night-time check-ins",
    "manager_activity_share": "manager's share of all group check-ins (a seller seldom uses the plan)",
    "left_frac": "share of seats that have already been vacated and refilled",
    "median_tenure_days": "median days a departed member stayed (about 30 = one billing cycle)",
    "median_invite_hours": "median hours between invite and join",
    "frac_invite_lt_6h": "share of joins that happen within 6 hours of the invite",
    "frac_joins_clustered": "share of joins within 3 days of the previous join",
    "n_departures": "number of members who left",
    "median_account_age_days": "median age of member accounts when they joined (days)",
    "frac_young_accounts": "share of members whose account was under 30 days old when joining",
    "manager_account_age_days": "age of the manager's account (days)",
    "frac_members_shared_device": "share of members whose device also appears in another group",
    "max_device_groups": "largest number of groups one member device appears in",
    "proxy_share": "share of member check-ins flagged as proxy / VPN",
    "instrument_managers": "number of managers paying with the same card",
    "component_groups": "groups linked to this one via shared cards or devices (seller ring size)",
}


def _km(xy: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(xy[a] - xy[b], axis=1)


def operator_components(members: pd.DataFrame, groups: pd.DataFrame, max_device_groups: int = 20) -> pd.Series:
    """Connected component of each group in the graph group--device / group--payment card.

    Label-free. Devices seen in more than ``max_device_groups`` groups are skipped
    (generic hardware would glue unrelated groups together - a 'supernode').
    """
    dev = members[["group_id", "device_id"]].drop_duplicates()
    dev_groups = dev.groupby("device_id")["group_id"].transform("nunique")
    dev = dev[dev_groups <= max_device_groups]
    n_g = int(groups["group_id"].max()) + 1
    n_d = int(dev["device_id"].max()) + 1
    n_i = int(groups["instrument_id"].max()) + 1
    rows = np.concatenate([dev["group_id"].to_numpy(), groups["group_id"].to_numpy()])
    cols = np.concatenate([n_g + dev["device_id"].to_numpy(), n_g + n_d + groups["instrument_id"].to_numpy()])
    adj = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_g + n_d + n_i,) * 2)
    _, label = connected_components(adj, directed=False)
    return pd.Series(label[: n_g], index=np.arange(n_g), name="component_id")


def build_group_features(data: SimData) -> pd.DataFrame:
    """One row per group, indexed by group_id, plus a ``component_id`` column for splitting."""
    groups, members, checkins, xy = data.groups, data.members, data.checkins, data.cell_xy
    gidx = groups["group_id"].to_numpy()
    out = pd.DataFrame(index=pd.Index(gidx, name="group_id"))

    # ---- membership today -------------------------------------------------------------
    cur = members[(members["join_day"] <= WINDOW_DAYS)
                  & (members["leave_day"].isna() | (members["leave_day"] > WINDOW_DAYS))]
    cur_ids = set(cur["account_id"])
    out["n_current_members"] = cur.groupby("group_id").size().reindex(gidx).fillna(0).to_numpy()
    out["n_account_countries"] = cur.groupby("group_id")["account_country"].nunique().reindex(gidx).fillna(0).to_numpy()

    # ---- where does each member sleep? (proxy-flagged check-ins are ignored) ----------------
    ck = checkins[checkins["account_id"].isin(cur_ids)].merge(
        members[["account_id", "group_id", "is_manager", "account_country"]], on="account_id")
    ck["city"] = ck["cell"] // CELLS_PER_CITY
    ck["country"] = ck["city"] // CITIES_PER_COUNTRY
    night = ck[ck["is_night"] & ~ck["is_proxy"]]
    cnt = night.groupby(["account_id", "cell"]).size().rename("n").reset_index()
    cnt = cnt.sort_values(["account_id", "n"], ascending=[True, False]).drop_duplicates("account_id")
    acc = cur[["account_id", "group_id", "is_manager"]].merge(
        cnt[["account_id", "cell"]].rename(columns={"cell": "night_cell"}), on="account_id", how="left")

    # the group's home network = the most common member night cell (manager breaks ties)
    votes = acc.dropna(subset=["night_cell"]).copy()
    votes["w"] = 1.0 + 0.5 * votes["is_manager"]
    votes = votes.groupby(["group_id", "night_cell"])["w"].sum().reset_index()
    votes = votes.sort_values(["group_id", "w"], ascending=[True, False]).drop_duplicates("group_id")
    home = votes.set_index("group_id")["night_cell"].rename("group_home")
    acc = acc.join(home, on="group_id")
    mgr = acc[acc["is_manager"]].set_index("group_id")["night_cell"].rename("mgr_cell")
    acc = acc.join(mgr, on="group_id")

    night = night.join(home, on="group_id")
    night["at_home"] = night["cell"] == night["group_home"]
    share = night.groupby("account_id")["at_home"].mean().rename("night_share_home")
    acc = acc.join(share, on="account_id")

    mem = acc[~acc["is_manager"]].copy()
    have = mem["night_cell"].notna() & mem["mgr_cell"].notna()
    mem["at_home_mode"] = (mem["night_cell"] == mem["group_home"]).astype(float).where(mem["night_cell"].notna())
    mem["same_city"] = ((mem["night_cell"] // CELLS_PER_CITY) == (mem["mgr_cell"] // CELLS_PER_CITY)).astype(float).where(have)
    mem["dist"] = np.nan
    mem.loc[have, "dist"] = _km(xy, mem.loc[have, "night_cell"].astype(int).to_numpy(), mem.loc[have, "mgr_cell"].astype(int).to_numpy())
    mem["city"] = mem["night_cell"] // CELLS_PER_CITY
    g = mem.groupby("group_id")
    out["frac_members_at_group_home"] = g["at_home_mode"].mean().reindex(gidx)
    out["mean_night_share_home"] = g["night_share_home"].mean().reindex(gidx)
    out["median_dist_km"] = g["dist"].median().reindex(gidx)
    out["max_dist_km"] = g["dist"].max().reindex(gidx)
    out["frac_members_same_city"] = g["same_city"].mean().reindex(gidx)
    out["n_member_cities"] = g["city"].nunique().reindex(gidx)
    out["frac_members_no_night_data"] = g["night_cell"].apply(lambda s: s.isna().mean()).reindex(gidx)

    nm = ck[~ck["is_manager"]]
    out["frac_checkins_foreign_country"] = (nm["country"] != nm["account_country"]).groupby(nm["group_id"]).mean().reindex(gidx)
    out["proxy_share"] = nm.groupby("group_id")["is_proxy"].mean().reindex(gidx)
    mc = ck["is_manager"].groupby(ck["group_id"]).mean()
    out["manager_activity_share"] = mc.reindex(gidx)

    # ---- membership dynamics: use the full history of non-manager seats -----------------------
    seats = members[~members["is_manager"] & (members["join_day"] <= WINDOW_DAYS)].sort_values(["group_id", "join_day"])
    left = seats["leave_day"].notna()
    seats = seats.assign(
        left=left, tenure=(seats["leave_day"] - seats["join_day"]),
        gap=seats.groupby("group_id")["join_day"].diff(),
        quick=seats["invite_hours"] < 6,
    )
    sg = seats.groupby("group_id")
    out["left_frac"] = sg["left"].mean().reindex(gidx)
    out["n_departures"] = sg["left"].sum().reindex(gidx).fillna(0)
    out["median_tenure_days"] = seats[seats["left"]].groupby("group_id")["tenure"].median().reindex(gidx)
    out["median_invite_hours"] = sg["invite_hours"].median().reindex(gidx)
    out["frac_invite_lt_6h"] = sg["quick"].mean().reindex(gidx)
    out["frac_joins_clustered"] = (seats["gap"] < 3).where(seats["gap"].notna()).groupby(seats["group_id"]).mean().reindex(gidx)

    # ---- accounts and devices -----------------------------------------------------------------
    out["median_account_age_days"] = sg["account_age_days"].median().reindex(gidx)
    out["frac_young_accounts"] = (seats["account_age_days"] < 30).groupby(seats["group_id"]).mean().reindex(gidx)
    manager_age = members[members["is_manager"]].set_index("group_id")["account_age_days"]
    out["manager_account_age_days"] = manager_age.reindex(gidx).to_numpy()
    dev_groups = members.groupby("device_id")["group_id"].nunique().rename("dev_groups")
    cm = members.join(dev_groups, on="device_id")
    out["frac_members_shared_device"] = (cm["dev_groups"] > 1).groupby(cm["group_id"]).mean().reindex(gidx)
    out["max_device_groups"] = cm.groupby("group_id")["dev_groups"].max().reindex(gidx)

    # ---- seller rings ---------------------------------------------------------------------------
    instr = groups.set_index("group_id")["instrument_id"]
    per_instr = instr.groupby(instr).transform("size")
    out["instrument_managers"] = per_instr.reindex(gidx).to_numpy()
    comp = operator_components(members, groups)
    out["component_groups"] = comp.map(comp.value_counts()).reindex(gidx).to_numpy()
    out["component_id"] = comp.reindex(gidx).to_numpy()
    return out
