"""Synthetic family-plan platform: honest households versus resold slots.

WHY A SIMULATOR?  Nobody outside Google can see real family-group logs, so this module builds a
*made-up* subscription platform from a documented set of rules (see docs/family_plan_resale_detection.md).
Everything here is an ASSUMPTION written as code. A detector that scores well on this data has shown
that its signals work *under these assumptions*; it has NOT shown how well any real system performs.

What is simulated
-----------------
* A tiny world: 5 countries x 20 cities x 400 "cells". A cell stands for one home network (a Wi-Fi /
  IP-prefix); two check-ins from the same cell ~ "same home network".
* Honest family groups (95%): ordinary households plus six hard cases that LOOK suspicious but are
  not commercial resale (student living away, traveller abroad, remote relative, adult child in
  another flat of the same city, VPN user, rotating roommates).
* Resold groups (5%), run by "operators" (sellers) who may own several groups:
    - ``marketplace``: real strangers buy a seat for ~30 days, then are replaced.
    - ``farmed``: the seller makes fresh accounts in bulk and reuses a small device pool.
* ``evasion`` in [0, 1]: probability that a seller adapts: buyers tunnel through the manager's own
  home router (their traffic then shows the manager's exact home network, unless the tunnel is
  flagged as proxy), joins and churn are staggered, the manager acts like a normal user, and farmed
  accounts are aged and given their own devices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

N_COUNTRIES = 5
CITIES_PER_COUNTRY = 20
CELLS_PER_CITY = 400
N_CITIES = N_COUNTRIES * CITIES_PER_COUNTRY
N_CELLS = N_CITIES * CELLS_PER_CITY
WINDOW_DAYS = 60.0  # check-ins are observed on days [0, 60]; groups are scored at day 60

HONEST_TYPES = ["nuclear", "student_away", "traveler", "remote_relative", "same_city_adult", "vpn_user", "roommates"]
HONEST_TYPE_P = [0.72, 0.08, 0.05, 0.04, 0.06, 0.03, 0.02]

# (share of night check-ins at home, share of day check-ins at home, share of day check-ins at work)
_ROUTINE = (0.90, 0.45, 0.40)


@dataclass(frozen=True)
class SimConfig:
    n_groups: int = 20_000
    resale_rate: float = 0.05  # ASSUMED share of family groups that are resold
    evasion: float = 0.0  # 0 = sellers ignore detection; 1 = every seller adapts
    tunnel_flag_prob: float = 0.3  # ASSUMED chance the platform flags a home-router tunnel as proxy/VPN
    seed: int = 0


@dataclass
class SimData:
    groups: pd.DataFrame  # one row per family group (truth_* columns = hidden ground truth)
    members: pd.DataFrame  # one row per (account, group) membership
    checkins: pd.DataFrame  # device check-ins: account, day, cell, is_night, is_proxy
    cell_xy: np.ndarray  # [N_CELLS, 2] coordinates in km


def cell_city(cell: np.ndarray | int) -> np.ndarray | int:
    return np.asarray(cell) // CELLS_PER_CITY


def city_country(city: np.ndarray | int) -> np.ndarray | int:
    return np.asarray(city) // CITIES_PER_COUNTRY


def build_world(seed: int = 12345) -> np.ndarray:
    """Cell coordinates (km). Countries are 3000 km apart, cities spread over 1000x1000 km."""
    rng = np.random.default_rng(seed)
    city_xy = rng.uniform(0, 1000, (N_CITIES, 2))
    city_xy[:, 0] += 3000.0 * city_country(np.arange(N_CITIES))
    cell_city_idx = np.repeat(np.arange(N_CITIES), CELLS_PER_CITY)
    return city_xy[cell_city_idx] + rng.normal(0, 5.0, (N_CELLS, 2))


class _Ids:
    def __init__(self) -> None:
        self.account = self.device = self.instrument = 0

    def new_account(self) -> int:
        self.account += 1
        return self.account

    def new_device(self) -> int:
        self.device += 1
        return self.device

    def new_instrument(self) -> int:
        self.instrument += 1
        return self.instrument


def _random_cell_in_city(rng: np.random.Generator, city: int) -> int:
    return int(city * CELLS_PER_CITY + rng.integers(CELLS_PER_CITY))


def _random_cell_in_country(rng: np.random.Generator, country: int) -> int:
    return _random_cell_in_city(rng, int(country * CITIES_PER_COUNTRY + rng.integers(CITIES_PER_COUNTRY)))


def _other_city_same_country(rng: np.random.Generator, city: int) -> int:
    country = int(city_country(city))
    while True:
        c = int(country * CITIES_PER_COUNTRY + rng.integers(CITIES_PER_COUNTRY))
        if c != city:
            return c


def _member(**kw) -> dict:
    base = dict(
        is_manager=False, leave_day=np.nan, invite_hours=np.nan, k_checkins=30,
        night_home=_ROUTINE[0], day_home=_ROUTINE[1], day_work=_ROUTINE[2],
        p_visit_group_home=0.0, trip_start=np.nan, trip_len=0.0, trip_city=-1,
        overlay_kind=0, overlay_frac=0.0, overlay_proxy_prob=0.0, behavior="normal",
    )
    base.update(kw)
    return base


def _operators(rng: np.random.Generator, n_resale: int, ids: _Ids) -> list[dict]:
    """Sellers with a heavy-tailed number of groups; they reuse a home cell, devices and a card."""
    ops: list[dict] = []
    remaining = n_resale
    while remaining > 0:
        size = int(min(12, rng.zipf(2.2), remaining))
        country = int(rng.integers(N_COUNTRIES))
        ops.append(dict(
            id=len(ops), n_groups=size, kind="marketplace" if rng.random() < 0.7 else "farmed",
            country=country, base_cell=_random_cell_in_country(rng, country),
            device_pool=[ids.new_device() for _ in range(5)], instrument=ids.new_instrument(),
        ))
        remaining -= size
    return ops


def _honest_group(rng, gid, ids, rows, honest_instruments):
    gtype = str(rng.choice(HONEST_TYPES, p=HONEST_TYPE_P))
    size = int(rng.choice([2, 3, 4, 5, 6], p=[0.20, 0.25, 0.25, 0.20, 0.10]))
    country = int(rng.integers(N_COUNTRIES))
    city = int(country * CITIES_PER_COUNTRY + rng.integers(CITIES_PER_COUNTRY))
    home = _random_cell_in_city(rng, city)
    created = float(rng.uniform(-365, 55))

    if honest_instruments and rng.random() < 0.02:  # two spouses paying with one card
        instrument = int(rng.choice(honest_instruments))
    else:
        instrument = ids.new_instrument()
        honest_instruments.append(instrument)

    manager = ids.new_account()
    rows.append(_member(
        account_id=manager, group_id=gid, is_manager=True, join_day=created,
        account_age_days=float(rng.lognormal(np.log(1100), 0.9)), account_country=country,
        device_id=ids.new_device(), home_cell=home, work_cell=_random_cell_in_city(rng, city),
        group_home_cell=home, k_checkins=8 if rng.random() < 0.10 else 30,
    ))
    affected = int(rng.integers(1, size)) if gtype not in ("nuclear", "roommates") else -1  # the odd member
    for i in range(1, size):
        join = created + (rng.exponential(0.5) if rng.random() < 0.5 else rng.exponential(10.0))
        if join > WINDOW_DAYS:
            continue
        kw = dict(
            account_id=ids.new_account(), group_id=gid, join_day=float(join),
            account_age_days=float(max(1.0, rng.lognormal(np.log(900), 1.0))), account_country=country,
            device_id=ids.new_device(), home_cell=home, work_cell=_random_cell_in_city(rng, city),
            group_home_cell=home, invite_hours=float(rng.lognormal(np.log(20), 1.2)),
            night_home=float(np.clip(rng.normal(0.8, 0.12), 0.35, 0.98)),
        )
        if gtype == "roommates":  # friends sharing a flat: quick invites, people rotate often
            kw["invite_hours"] = float(rng.lognormal(np.log(4), 1.0))
            if rng.random() < 0.35:
                kw["leave_day"] = float(join + rng.uniform(30, 120))
        elif rng.random() < 0.04:  # ordinary family churn: someone leaves, maybe replaced later
            kw["leave_day"] = float(join + rng.uniform(20, 200))
        if i == affected:
            if gtype in ("student_away", "remote_relative", "same_city_adult"):
                own_city = city if gtype == "same_city_adult" else _other_city_same_country(rng, city)
                kw.update(home_cell=_random_cell_in_city(rng, own_city),
                          work_cell=_random_cell_in_city(rng, own_city), behavior=gtype,
                          p_visit_group_home={"student_away": 0.12, "same_city_adult": 0.10}.get(gtype, 0.01))
            elif gtype == "traveler":
                foreign = int((country + 1 + rng.integers(N_COUNTRIES - 1)) % N_COUNTRIES)
                kw.update(trip_start=float(rng.uniform(0, 45)), trip_len=float(rng.uniform(7, 20)),
                          trip_city=int(foreign * CITIES_PER_COUNTRY + rng.integers(CITIES_PER_COUNTRY)),
                          behavior="traveler")
            elif gtype == "vpn_user":
                kw.update(overlay_kind=1, overlay_frac=0.6, overlay_proxy_prob=0.9, behavior="vpn_user")
        rows.append(_member(**kw))
    return dict(group_id=gid, manager_account_id=manager, instrument_id=instrument, created_day=created,
                truth_resale=0, truth_type=gtype, truth_operator=-1, truth_spoof_share=0.0)


def _resale_group(rng, gid, ids, rows, op, evasion, tunnel_flag=0.3):
    kind = op["kind"]
    country, base = op["country"], op["base_cell"]
    manager_city = int(cell_city(base))
    created = float(rng.uniform(-120, 50))
    manager = ids.new_account()
    shared_dev = rng.random() < (0.6 if kind == "marketplace" else 1.0)
    adapts = rng.random() < evasion  # this seller reacts to detection
    rows.append(_member(
        account_id=manager, group_id=gid, is_manager=True, join_day=created,
        account_age_days=float(rng.lognormal(np.log(300 if kind == "marketplace" else 200), 1.0)),
        account_country=country, device_id=int(rng.choice(op["device_pool"])) if shared_dev else ids.new_device(),
        home_cell=base, work_cell=base, group_home_cell=base,
        k_checkins=30 if adapts else 8, behavior="manager" if adapts else "idle_manager",
    ))
    # one billing length per group: most sellers sell 1-month seats, some sell longer terms
    base_tenure = float(rng.choice([30, 90, 180, 365], p=[0.5, 0.25, 0.15, 0.10]))
    local = kind == "marketplace" and rng.random() < 0.25  # buyers are people from the seller's own city
    n_slots = int(rng.choice([3, 4, 5], p=[0.3, 0.4, 0.3]))
    spoofers = tenants = 0
    for _ in range(n_slots):
        join = created + rng.exponential(8.0 if adapts else 1.5)
        while join <= WINDOW_DAYS:
            tenure = rng.uniform(60, 150) if adapts else base_tenure * rng.uniform(0.85, 1.15)
            leave = join + tenure
            leaves_in_window = leave <= WINDOW_DAYS
            tenants += 1
            slow = adapts or rng.random() < 0.30  # a share of buyers take a while to accept
            if kind == "marketplace":
                acc_country = country if rng.random() < 0.94 else int((country + 1 + rng.integers(N_COUNTRIES - 1)) % N_COUNTRIES)
                spoof = rng.random() < evasion
                spoofers += spoof
                buyer_cell = _random_cell_in_city(rng, manager_city) if local else _random_cell_in_country(rng, acc_country)
                kw = dict(
                    account_age_days=float(max(1.0, rng.lognormal(np.log(400), 1.1))), account_country=acc_country,
                    device_id=ids.new_device(), home_cell=buyer_cell,
                    invite_hours=float(rng.lognormal(np.log(18 if slow else 2), 1.2 if slow else 0.8)),
                    behavior="buyer_spoof" if spoof else "buyer",
                )
                if spoof:  # traffic tunnelled through the manager's home router: exact home network
                    kw.update(overlay_kind=2, overlay_frac=0.7, overlay_proxy_prob=tunnel_flag)
            else:  # farmed: fresh accounts, small shared device pool, partly driven from the seller's home
                kw = dict(
                    account_age_days=float(rng.uniform(30, 400) if adapts else rng.uniform(0, 14)),
                    account_country=country,
                    device_id=ids.new_device() if adapts else int(rng.choice(op["device_pool"])),
                    home_cell=base, invite_hours=float(rng.lognormal(np.log(18 if slow else 0.5), 1.2 if slow else 0.6)),
                    k_checkins=12, overlay_kind=3, overlay_frac=0.5, overlay_proxy_prob=0.4, behavior="farmed",
                )
            kw["work_cell"] = _random_cell_in_city(rng, int(cell_city(kw["home_cell"])))
            rows.append(_member(
                account_id=ids.new_account(), group_id=gid, join_day=float(join),
                leave_day=float(leave) if leaves_in_window else np.nan,
                group_home_cell=base, night_home=float(np.clip(rng.normal(0.8, 0.12), 0.35, 0.98)), **kw,
            ))
            if not leaves_in_window:
                break
            join = leave + rng.exponential(5.0 if adapts else 1.0)
    return dict(group_id=gid, manager_account_id=manager,
                instrument_id=op["instrument"] if rng.random() < (0.7 if kind == "marketplace" else 0.85) else ids.new_instrument(),
                created_day=created, truth_resale=1, truth_type=kind, truth_operator=op["id"],
                truth_spoof_share=spoofers / max(1, tenants))


def _simulate_checkins(members: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Vectorised: draw every member's check-ins from their behaviour profile."""
    lo = np.maximum(members["join_day"].to_numpy(), 0.0)
    hi = np.minimum(members["leave_day"].fillna(np.inf).to_numpy(), WINDOW_DAYS)
    k = np.where(hi > lo + 0.5, members["k_checkins"].to_numpy(), 0)
    idx = np.repeat(np.arange(len(members)), k)
    n = len(idx)
    col = lambda name: members[name].to_numpy()[idx]  # noqa: E731

    t = lo[idx] + rng.random(n) * (hi[idx] - lo[idx])
    night = rng.random(n) < 0.4
    home, work, group_home = col("home_cell"), col("work_cell"), col("group_home_cell")
    in_city = (home // CELLS_PER_CITY) * CELLS_PER_CITY + rng.integers(0, CELLS_PER_CITY, n)
    u = rng.random(n)
    cell = np.where(night, np.where(u < col("night_home"), home, in_city),
                    np.where(u < col("day_home"), home, np.where(u < col("day_home") + col("day_work"), work, in_city)))
    cell = np.where(rng.random(n) < col("p_visit_group_home"), group_home, cell)
    trip_start, trip_len = col("trip_start"), col("trip_len")
    in_trip = (t >= trip_start) & (t < trip_start + trip_len)  # NaN start -> False
    trip_cell = col("trip_city") * CELLS_PER_CITY + rng.integers(0, CELLS_PER_CITY, n)
    cell = np.where(in_trip, trip_cell, cell)

    kind, frac = col("overlay_kind"), col("overlay_frac")
    country = col("account_country")
    overlay_cell = np.select(
        [kind == 1, kind == 2, kind == 3],
        [rng.integers(0, N_CELLS, n),
         group_home,
         country * CITIES_PER_COUNTRY * CELLS_PER_CITY + rng.integers(0, CITIES_PER_COUNTRY * CELLS_PER_CITY, n)],
        default=cell,
    )
    overlaid = (kind > 0) & (rng.random(n) < frac)
    cell = np.where(overlaid, overlay_cell, cell)
    proxy = (overlaid & (rng.random(n) < col("overlay_proxy_prob"))) | (rng.random(n) < 0.01)
    return pd.DataFrame({
        "account_id": col("account_id").astype(np.int64), "day": t.astype(np.float32),
        "cell": cell.astype(np.int32), "is_night": night, "is_proxy": proxy,
    })


def simulate(cfg: SimConfig = SimConfig()) -> SimData:
    rng = np.random.default_rng(cfg.seed)
    ids = _Ids()
    n_resale = int(round(cfg.n_groups * cfg.resale_rate))
    ops = _operators(rng, n_resale, ids)
    resale_queue = [op for op in ops for _ in range(op["n_groups"])]
    rng.shuffle(resale_queue)
    is_resale = np.zeros(cfg.n_groups, dtype=bool)
    is_resale[rng.choice(cfg.n_groups, n_resale, replace=False)] = True

    rows: list[dict] = []
    groups: list[dict] = []
    honest_instruments: list[int] = []
    for gid in range(cfg.n_groups):
        if is_resale[gid]:
            groups.append(_resale_group(rng, gid, ids, rows, resale_queue.pop(), cfg.evasion, cfg.tunnel_flag_prob))
        else:
            groups.append(_honest_group(rng, gid, ids, rows, honest_instruments))
    members = pd.DataFrame(rows)
    return SimData(pd.DataFrame(groups), members, _simulate_checkins(members, rng), build_world())
