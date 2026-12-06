"""Trust & Safety analyst console (Streamlit).

Run from the project root:   streamlit run app/dashboard.py

Everything shown is computed on the held-out TEST split with thresholds taken from the
validation split. Ground-truth labels are shown only because this is an offline study.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import lightgbm as lgb  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
import yaml  # noqa: E402

from slotwatch.analysis import alert_rate_matched_threshold, drift_over_time  # noqa: E402
from slotwatch.data import load_ieee_cis, temporal_split  # noqa: E402
from slotwatch.decision import ALLOW, CHALLENGE, SUSPEND, TIER_NAMES, Costs, assign_tiers, expected_cost  # noqa: E402
from slotwatch.evaluation import fpr_at_threshold, recall_at_threshold, threshold_at_fpr  # noqa: E402
from slotwatch.features import FEATURE_DESCRIPTIONS, build_feature_matrix  # noqa: E402
from slotwatch.models import reason_codes, rule_score  # noqa: E402

st.set_page_config(page_title="Trust & Safety Console", layout="wide")

TIER_COLORS = {ALLOW: "#22c55e", CHALLENGE: "#f59e0b", SUSPEND: "#ef4444"}
NODE_COLORS = {"account": "#ef4444", "holder": "#f59e0b", "device": "#3b82f6"}


@st.cache_resource(show_spinner="Loading data, features and model (first run only)...")
def load_context():
    cfg = yaml.safe_load((ROOT / "configs" / "ieee_cis.yaml").read_text(encoding="utf-8"))
    ds, ft = cfg["dataset"], cfg["features"]
    art = ROOT / cfg["artifacts"]["export_dir"]
    if not (art / "lgbm_seed0.txt").exists():
        return None

    df = load_ieee_cis(str(ROOT / ds["processed_dir"]), str(ROOT / ds["raw_dir"]))
    sp = temporal_split(df, ds["train_ratio"], ds["val_ratio"])
    _, X_va, X_te, graph = build_feature_matrix(
        sp, ft["max_device_accounts"], ft["max_holder_accounts"], ft["label_delay_days"]
    )
    booster = lgb.Booster(model_file=str(art / "lgbm_seed0.txt"))
    names = booster.feature_name()

    comp_nodes: dict[int, list[str]] = defaultdict(list)
    for node, cid in graph._comp_id.items():
        comp_nodes[cid].append(node)

    return {
        "cfg": cfg,
        "sp": sp,
        "X_te": X_te,
        "graph": graph,
        "comp_nodes": comp_nodes,
        "booster": booster,
        "names": names,
        "y_va": sp.val["isFraud"].to_numpy(),
        "y_te": sp.test["isFraud"].to_numpy(),
        "a_te": sp.test["TransactionAmt"].to_numpy(),
        "t_te": sp.test["TransactionDT"].to_numpy(),
        "s_va": booster.predict(X_va[names]),
        "s_te": booster.predict(X_te[names]),
        "r_va": rule_score(sp.val, X_va),
        "r_te": rule_score(sp.test, X_te),
    }


@st.cache_data(show_spinner=False)
def load_family_results() -> dict | None:
    res_path = ROOT / "artifacts" / "family_plan" / "results.json"
    if not res_path.exists():
        return None
    data = json.loads(res_path.read_text(encoding="utf-8"))
    ex_path = ROOT / "artifacts" / "family_plan" / "example_flags.json"
    examples = json.loads(ex_path.read_text(encoding="utf-8")) if ex_path.exists() else []
    return {"results": data, "examples": examples}


def ring_figure(graph, comp_nodes, cid: int) -> go.Figure | None:
    nodes = comp_nodes.get(cid, [])
    if len(nodes) < 2 or len(nodes) > 80:
        return None
    sub = graph.graph.subgraph(nodes)
    pos = nx.spring_layout(sub, seed=42, k=0.9)
    ex, ey = [], []
    for u, v in sub.edges():
        ex += [pos[u][0], pos[v][0], None]
        ey += [pos[u][1], pos[v][1], None]
    fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=1, color="#94a3b8"), hoverinfo="none"))
    for kind, color in NODE_COLORS.items():
        ns = [n for n in sub.nodes() if sub.nodes[n].get("kind") == kind]
        if ns:
            fig.add_trace(
                go.Scatter(
                    x=[pos[n][0] for n in ns],
                    y=[pos[n][1] for n in ns],
                    mode="markers",
                    name=kind,
                    marker=dict(size=14, color=color, line=dict(width=1, color="#0f172a")),
                    hovertext=[n.split(":", 1)[0] for n in ns],
                )
            )
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0), xaxis_visible=False, yaxis_visible=False)
    return fig


ctx = load_context()
st.title("Trust & Safety Console")
st.caption(
    "Real IEEE-CIS (Vesta) data, temporal split. Thresholds come from validation; every number below is measured "
    "on the held-out test split. Costs are ASSUMED business numbers, not facts about any company."
)
if ctx is None:
    st.error("Model artifacts not found. Run `python scripts/train_guard.py` first.")
    st.stop()

y_va, y_te, a_te, t_te = ctx["y_va"], ctx["y_te"], ctx["a_te"], ctx["t_te"]
s_va, s_te, r_va, r_te = ctx["s_va"], ctx["s_te"], ctx["r_va"], ctx["r_te"]
base_costs = ctx["cfg"]["costs"]

# ------------------------------------------------------------------ sidebar controls
with st.sidebar:
    st.header("Policy")
    susp_budget = st.slider("SUSPEND budget (max % of clean users)", 0.05, 3.0, 0.5, 0.05, format="%.2f%%") / 100
    chal_budget = st.slider("Any-action budget (SUSPEND + CHALLENGE)", 0.5, 15.0, 3.0, 0.5, format="%.1f%%") / 100
    method = st.radio(
        "How the threshold is set",
        ["Validation labels (default)", "Alert-rate matched (label-free)"],
        help="The second option flags the same share of traffic as validation did, using test SCORES only (no labels).",
    )
    st.header("Assumed costs")
    fp_susp = st.slider("Wrongly suspending a clean user ($)", 10, 5000, int(base_costs["false_positive_suspend_usd"]), 10)
    fp_chal = st.slider("One step-up challenge ($)", 0.5, 50.0, float(base_costs["false_positive_challenge_usd"]), 0.5)
    deterrence = st.slider("Fraud stopped by a challenge", 0, 95, int(base_costs["challenge_deterrence_rate"] * 100), 5, format="%d%%") / 100

costs = Costs(float(fp_susp), float(fp_chal), float(deterrence))
chal_budget = max(chal_budget, susp_budget)

t_susp_val = threshold_at_fpr(y_va, s_va, susp_budget)
t_chal_val = threshold_at_fpr(y_va, s_va, chal_budget)
if method.startswith("Alert-rate"):
    t_susp = alert_rate_matched_threshold(s_va, t_susp_val, s_te)
    t_chal = alert_rate_matched_threshold(s_va, t_chal_val, s_te)
else:
    t_susp, t_chal = t_susp_val, t_chal_val
t_chal = min(t_chal, t_susp)

tiers = assign_tiers(s_te, t_chal, t_susp)
rule_tiers = assign_tiers(
    r_te, min(threshold_at_fpr(y_va, r_va, chal_budget), threshold_at_fpr(y_va, r_va, susp_budget)), threshold_at_fpr(y_va, r_va, susp_budget)
)
allow_tiers = np.full(len(y_te), ALLOW, dtype=np.int8)
cost = {n: expected_cost(y_te, a_te, t, costs) for n, t in (("LightGBM", tiers), ("Rule baseline", rule_tiers), ("Allow-all", allow_tiers))}

fraud, clean = y_te == 1, y_te == 0
real_susp_fpr = float((tiers[clean] == SUSPEND).mean())
real_any_fpr = float((tiers[clean] >= CHALLENGE).mean())
allow_total = cost["Allow-all"]["total"]
chg = {n: (c["total"] - allow_total) / allow_total for n, c in cost.items()}

tab_policy, tab_drift, tab_case, tab_family, tab_about = st.tabs(
    ["Policy", "Threshold drift", "Investigate a transaction", "Family-plan resale (Part A)", "About & limits"]
)

# ------------------------------------------------------------------ policy
with tab_policy:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fraud caught (any action)", f"{(tiers[fraud] >= CHALLENGE).mean():.1%}", f"SUSPEND only: {(tiers[fraud] == SUSPEND).mean():.1%}", delta_color="off")
    c2.metric("Clean users suspended (realised)", f"{real_susp_fpr:.2%}", f"{(real_susp_fpr - susp_budget) * 100:+.2f} pts vs {susp_budget:.2%} budget", delta_color="inverse")
    c3.metric("Clean users flagged (any action)", f"{real_any_fpr:.2%}", f"{(real_any_fpr - chal_budget) * 100:+.2f} pts vs {chal_budget:.2%} budget", delta_color="inverse")
    c4.metric("Cost vs allow-all", f"{chg['LightGBM']:+.1%}", f"Rule baseline: {chg['Rule baseline']:+.1%}", delta_color="off")

    if real_susp_fpr > susp_budget * 1.1 or real_any_fpr > chal_budget * 1.1:
        st.warning(
            "The budget set on validation was **exceeded on the test period**: thresholds drift as time passes. "
            "See the 'Threshold drift' tab."
        )

    n_clean_susp = float((tiers[clean] == SUSPEND).sum())
    n_clean_chal = float((tiers[clean] == CHALLENGE).sum())
    fraud_loss = cost["LightGBM"]["fraud_loss"]
    if n_clean_susp > 0:
        breakeven = (allow_total - fraud_loss - costs.false_positive_challenge * n_clean_chal) / n_clean_susp
        st.info(
            f"**Break-even:** with the other assumptions fixed, this policy costs less than doing nothing only while a "
            f"wrongful suspension costs under about **${breakeven:,.0f}**. Your current assumption is ${costs.false_positive_suspend:,.0f}."
        )

    left, right = st.columns(2)
    with left:
        counts = pd.Series({TIER_NAMES[t]: int((tiers == t).sum()) for t in (ALLOW, CHALLENGE, SUSPEND)})
        fig = go.Figure(go.Bar(x=counts.index, y=counts.values, marker_color=[TIER_COLORS[t] for t in (ALLOW, CHALLENGE, SUSPEND)]))
        fig.update_layout(title="Transactions per tier (test)", height=320, margin=dict(t=40, b=0), yaxis_type="log")
        st.plotly_chart(fig, width="stretch")
    with right:
        names_ = list(cost)
        fig = go.Figure(
            [
                go.Bar(name="Missed-fraud loss", x=names_, y=[cost[n]["fraud_loss"] for n in names_], marker_color="#ef4444"),
                go.Bar(name="False-positive cost", x=names_, y=[cost[n]["false_positive_cost"] for n in names_], marker_color="#3b82f6"),
            ]
        )
        fig.update_layout(barmode="stack", title="Expected cost on test ($, assumed costs)", height=320, margin=dict(t=40, b=0))
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ drift
with tab_drift:
    st.markdown(
        "A threshold is chosen on **validation** and then held fixed. Below: what that fixed SUSPEND threshold does, "
        "week by week, on the **test** period."
    )
    wk = drift_over_time(t_te, y_te, s_te, t_susp, bin_days=7)
    wk["week"] = wk["bin"] + 1
    fig = go.Figure(go.Scatter(x=wk["week"], y=wk["fpr"] * 100, mode="lines+markers", name="Realised FPR"))
    fig.add_hline(y=susp_budget * 100, line_dash="dash", line_color="#ef4444", annotation_text="budget")
    fig.update_layout(title="Clean users suspended per week (%)", xaxis_title="Test week", yaxis_title="%", height=330, margin=dict(t=40, b=0))
    st.plotly_chart(fig, width="stretch")
    show = wk[["week", "n", "n_fraud", "fraud_rate", "alert_rate", "fpr", "recall"]].copy()
    for col in ("fraud_rate", "alert_rate", "fpr", "recall"):
        show[col] = (show[col] * 100).round(2)
    st.dataframe(show.rename(columns={"fraud_rate": "fraud %", "alert_rate": "alerts %", "fpr": "FPR %", "recall": "recall %"}), hide_index=True)
    st.caption(
        "The last week is partial. Weekly FPR has roughly +/-0.06 pts of binomial noise and recall roughly +/-2 pts. "
        "Why the rate climbs is not established here: model staleness is a hypothesis, not a finding."
    )

# ------------------------------------------------------------------ case investigation
with tab_case:
    pick_tier = st.selectbox("Show transactions in tier", [TIER_NAMES[SUSPEND], TIER_NAMES[CHALLENGE], TIER_NAMES[ALLOW]])
    tier_id = {v: k for k, v in TIER_NAMES.items()}[pick_tier]
    idx_pool = np.flatnonzero(tiers == tier_id)
    if len(idx_pool) == 0:
        st.info("No transactions in this tier with the current settings.")
    else:
        top = idx_pool[np.argsort(-s_te[idx_pool])][:100]
        sp_test = ctx["sp"].test
        labels = {
            int(i): f"{int(sp_test.iloc[i]['TransactionID'])}  |  score {s_te[i]:.3f}  |  ${a_te[i]:,.2f}  |  actual: {'FRAUD' if y_te[i] else 'clean'}"
            for i in top
        }
        i = st.selectbox("Transaction", list(labels), format_func=lambda k: labels[k])
        row = sp_test.iloc[i]

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Risk score", f"{s_te[i]:.3f}")
        d2.metric("Action", TIER_NAMES[int(tiers[i])])
        d3.metric("Amount", f"${a_te[i]:,.2f}")
        d4.metric("Actual label (offline only)", "FRAUD" if y_te[i] else "clean")

        contrib = ctx["booster"].predict(ctx["X_te"].iloc[[i]][ctx["names"]], pred_contrib=True)[0][:-1]
        order = np.argsort(-contrib)
        shown = list(order[:6]) + [j for j in order[::-1][:3] if contrib[j] < 0]
        desc = [FEATURE_DESCRIPTIONS.get(ctx["names"][j], ctx["names"][j]) for j in shown]
        fig = go.Figure(
            go.Bar(
                x=[contrib[j] for j in shown],
                y=[f"{d[:60]}  [{ctx['X_te'].iloc[i][ctx['names'][j]]:.4g}]" for d, j in zip(desc, shown)],
                orientation="h",
                marker_color=["#ef4444" if contrib[j] > 0 else "#3b82f6" for j in shown],
            )
        )
        fig.update_layout(title="TreeSHAP reasons (log-odds; red raises risk, blue lowers it)", height=360, margin=dict(l=0, t=40, b=0), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")
        st.caption("Raw C*, D*, M* columns are masked by the data provider; only their column family is documented.")

        cid_val = ctx["graph"].entity_ids(sp_test.iloc[[i]])["component"].iloc[0]
        st.subheader("Linked entities (training-period graph)")
        if pd.isna(cid_val):
            st.write("This account, card holder and device were not seen in the training graph.")
        else:
            cid = int(cid_val)
            size = len(ctx["comp_nodes"].get(cid, []))
            fig_ring = ring_figure(ctx["graph"], ctx["comp_nodes"], cid)
            if fig_ring is None:
                st.write(f"Linked group has {size} node(s); " + ("too large to draw." if size > 80 else "nothing else is linked to it."))
            else:
                st.write(f"Linked group of {size} nodes (accounts, card holders, devices).")
                st.plotly_chart(fig_ring, width="stretch")

# ------------------------------------------------------------------ Part A: simulated family-plan resale
with tab_family:
    st.warning(
        "**Simulated data (Part A).** No real family-group logs are public. Numbers below come from a synthetic "
        "platform (`src/slotwatch/household/simulator.py`) and reflect those assumptions, not Google's internal system."
    )
    fam = load_family_results()
    if fam is None:
        st.info("Part A artifacts not found. Run `python scripts/run_family_study.py --seeds 3` first.")
    else:
        res = fam["results"]
        examples = fam["examples"]

        fc1, fc2, fc3 = st.columns(3)
        regime_label = fc1.radio(
            "Defender training regime",
            ["naive", "retrained"],
            format_func=lambda k: "Trained on non-adapting sellers (evasion=0)" if k == "naive" else "Retrained on half-adapted sellers (evasion=0.5)",
            horizontal=False,
        )
        budget_key = fc2.selectbox("Honest-group flag budget", ["0.005", "0.01", "0.03"], index=1, format_func=lambda k: f"{float(k):.1%}")
        evasion_pick = fc3.selectbox("Evasion level (for look-alikes & ladder)", ["0.0", "0.25", "0.5", "0.75", "1.0"], index=2)

        family_labels = {
            "only:policy_literal": "Declared country only",
            "only:geo_city": "City-level location",
            "only:geo_cell": "Exact home network",
            "only:dynamics": "Join / churn timing",
            "only:account_device": "Account age, devices, proxy",
            "only:operator_graph": "Seller ring (cards, devices)",
            "all": "All signals together",
            "all-minus:geo_cell": "All minus exact home network",
        }
        levels = ["0.0", "0.25", "0.5", "0.75", "1.0"]
        rec_key = f"recall@fpr{budget_key}"

        fig_ev = go.Figure()
        for key, label in family_labels.items():
            by_e = res["regimes"][regime_label].get(key)
            if not by_e:
                continue
            ys = [by_e[e][rec_key]["mean"] for e in levels]
            sd = [by_e[e][rec_key]["sd"] for e in levels]
            fig_ev.add_trace(
                go.Scatter(
                    x=[float(e) for e in levels],
                    y=ys,
                    error_y=dict(type="data", array=sd, visible=True),
                    mode="lines+markers",
                    name=label,
                    line=dict(width=3 if key == "all" else 2, dash="dash" if key.startswith("all-minus") else "solid"),
                )
            )
        fig_ev.update_layout(
            title=f"Resold groups caught vs seller adaptation ({res['n_seeds']} seeds, {float(budget_key):.1%} honest-group budget)",
            xaxis_title="Share of sellers who adapt (evasion)",
            yaxis_title="Recall (resold groups caught)",
            yaxis_range=[0, 1.05],
            height=380,
            margin=dict(t=45, b=10),
        )
        st.plotly_chart(fig_ev, width="stretch")

        left_f, right_f = st.columns(2)
        with left_f:
            stealth = res.get("stealth_retrained_test_evasion_1.0", {})
            if stealth:
                show_keys = ["only:geo_cell", "only:dynamics", "only:account_device", "all"]
                fig_st = go.Figure()
                for flag_prob, by_set in stealth.items():
                    fig_st.add_trace(
                        go.Bar(
                            name=f"Tunnel flagged {float(flag_prob):.0%}",
                            x=[family_labels[k] for k in show_keys],
                            y=[by_set[k][rec_key]["mean"] for k in show_keys],
                        )
                    )
                fig_st.update_layout(
                    barmode="group",
                    title="Stealth sensitivity (retrained defender, evasion=1.0)",
                    yaxis_title="Recall",
                    yaxis_range=[0, 1.05],
                    height=340,
                    margin=dict(t=45, b=10),
                )
                st.plotly_chart(fig_st, width="stretch")

        with right_f:
            by_type = res["flag_rate_by_type_at_1pct_budget"][regime_label][evasion_pick]
            honest_types = [t for t in by_type if t not in ("marketplace", "farmed")]
            fig_la = go.Figure(
                go.Bar(
                    x=[by_type[t]["mean"] * 100 for t in honest_types],
                    y=honest_types,
                    orientation="h",
                    marker_color="#4c78a8",
                )
            )
            fig_la.add_vline(x=1.0, line_dash="dash", line_color="#ef4444", annotation_text="1% overall budget")
            fig_la.update_layout(
                title=f"Honest look-alikes flagged at 1% budget (evasion={evasion_pick})",
                xaxis_title="% of honest group type flagged",
                height=340,
                margin=dict(t=45, b=10),
            )
            st.plotly_chart(fig_la, width="stretch")

        st.subheader(f"Notice-then-pause ladder (regime={regime_label}, evasion={evasion_pick})")
        ladder = res["ladder"][regime_label][evasion_pick]
        ladder_rows = [
            {
                "Group type": gtype,
                "Paused (%)": round(vals["paused"]["mean"] * 100, 2),
                "Warned then cleared (%)": round(vals["warned_then_cleared"]["mean"] * 100, 2),
                "Paused without verification (%)": round(vals["paused_without_verification_step"]["mean"] * 100, 2),
            }
            for gtype, vals in ladder.items()
        ]
        st.dataframe(pd.DataFrame(ladder_rows), hide_index=True, width="stretch")

        if examples:
            st.subheader("Example high-risk groups with TreeSHAP reasons (seed 0, evasion=0)")
            ex_df = pd.DataFrame(
                [
                    {
                        "group_id": e["group_id"],
                        "score": round(e["score"], 4),
                        "truth": e["truth"],
                        "top_reasons": " | ".join(e["reasons"]),
                    }
                    for e in examples
                ]
            )
            st.dataframe(ex_df, hide_index=True, width="stretch")

# ------------------------------------------------------------------ about
with tab_about:
    st.markdown(
        """
**What this is.** An offline analyst console with two parts:
* **Part A (Family-plan resale tab):** a **simulated** platform testing which household, timing, device and seller-ring signals survive when resellers adapt, and which honest look-alikes get hit.
* **Part B (Policy / Drift / Investigate tabs):** a LightGBM scorer, TreeSHAP reasons, and a three-tier policy (ALLOW / CHALLENGE / SUSPEND) on the real IEEE-CIS payment dataset, with thresholds set on validation.

**Read these before trusting a number**
* Part A is synthetic: rates (5% resale, tunnel detection probability, verification pass rates) are assumptions, not measurements of Google's system.
* In Part B, thresholds set on validation did **not** hold on test: the realised false-positive rate was higher than the budget at every level tried.
* Dollar figures use **assumed** costs. The saving versus doing nothing flips to a loss once a wrongful suspension is expensive enough (see the break-even box).
* A challenge is assumed cheap and never to cause a lost sale; real step-up friction can drop customers.
* Fraud loss is the transaction amount only (no fees, no customer lifetime value).
* Most of the Part B model's signal comes from the provider's masked raw columns; the engineered gain comes from entity linkage and past confirmed-fraud history.
* Neither dataset has LLM/API request logs, so quota-pooling signals remain design notes (see `docs/abuse_mechanisms_and_detection.md`).
        """
    )
