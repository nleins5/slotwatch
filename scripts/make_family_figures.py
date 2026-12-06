"""Draw the family-plan study figures from artifacts/family_plan/results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = json.load(open("artifacts/family_plan/results.json"))
OUT = Path("docs/figures")
OUT.mkdir(parents=True, exist_ok=True)
LEVELS = ["0.0", "0.25", "0.5", "0.75", "1.0"]
KEY = "recall@fpr0.01"
COLORS = {"only:geo_city": "#999999", "only:geo_cell": "#d95f02", "only:dynamics": "#7570b3",
          "only:account_device": "#1b9e77", "only:operator_graph": "#e7298a", "all": "#000000"}
LABELS = {"only:geo_city": "city-level location", "only:geo_cell": "exact home network",
          "only:dynamics": "join / churn timing", "only:account_device": "account age, devices, proxy",
          "only:operator_graph": "seller ring (cards, devices)", "all": "all signals together"}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, regime, title in zip(axes, ("naive", "retrained"),
                             ("Defender trained when sellers do NOT adapt", "Defender RETRAINED against half-adapted sellers")):
    for name, color in COLORS.items():
        ys = [R["regimes"][regime][name][e][KEY]["mean"] for e in LEVELS]
        sd = [R["regimes"][regime][name][e][KEY]["sd"] for e in LEVELS]
        xs = [float(e) for e in LEVELS]
        ax.errorbar(xs, ys, yerr=sd, label=LABELS[name], color=color, lw=2.6 if name == "all" else 1.6,
                    marker="o", ms=4, capsize=2)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("share of sellers who adapt (evasion)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("resold groups caught\n(at 1% of honest groups flagged)")
axes[1].legend(fontsize=8, loc="lower left")
fig.suptitle("SIMULATED data: which signals survive when sellers adapt?", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "evasion_curves.png", dpi=160)

# stealth sensitivity
S = R["stealth_retrained_test_evasion_1.0"]
flags = list(S)
names = ["only:geo_cell", "only:dynamics", "only:account_device", "all"]
fig, ax = plt.subplots(figsize=(7.5, 4))
w = 0.25
for i, f in enumerate(flags):
    vals = [S[f][n][KEY]["mean"] for n in names]
    ax.bar([j + (i - 1) * w for j in range(len(names))], vals, w, label=f"tunnel flagged as proxy {float(f):.0%}")
ax.set_xticks(range(len(names)))
ax.set_xticklabels([LABELS[n] for n in names], fontsize=8)
ax.set_ylabel("resold groups caught at 1% budget")
ax.set_title("SIMULATED: all sellers adapted, defender retrained.\nHow much does it hinge on spotting the tunnel?", fontsize=10)
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "stealth_sensitivity.png", dpi=160)

# honest look-alikes
F = R["flag_rate_by_type_at_1pct_budget"]["naive"]["0.0"]
types = [t for t in F if t not in ("marketplace", "farmed")]
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.barh(types, [F[t]["mean"] * 100 for t in types], color="#4c78a8")
ax.axvline(1.0, color="red", ls="--", lw=1)
ax.text(1.05, -0.4, "overall 1% budget", color="red", fontsize=8)
ax.set_xlabel("% of this honest group type flagged")
ax.set_title("SIMULATED: who gets wrongly flagged? (honest look-alikes)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "honest_lookalikes.png", dpi=160)
print("figures written to", OUT)
