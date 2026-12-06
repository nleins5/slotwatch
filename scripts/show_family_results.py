"""Print the family-plan study results as plain tables (reads results.json)."""

from __future__ import annotations

import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "artifacts/family_plan/results.json"
r = json.load(open(path))
budget = sys.argv[2] if len(sys.argv) > 2 else "0.01"
for regime, by_set in r["regimes"].items():
    print(f"\n== trained {regime}: recall at {float(budget):.1%} honest-group budget; columns = test evasion 0/.25/.5/.75/1")
    for name, by in by_set.items():
        cells = " ".join(f"{by[e]['recall@fpr' + budget]['mean']:.2f}" for e in by)
        fpr = " ".join(f"{by[e]['realised_fpr@' + budget]['mean'] * 100:.1f}" for e in by)
        print(f"{name:26s} recall {cells} | FPR% {fpr}")
print("\n== flag rate by group type at 1% budget (trained naive)")
for e, d in r["flag_rate_by_type_at_1pct_budget"]["naive"].items():
    print(e, {k: round(v["mean"], 3) for k, v in d.items()})
print("\n== ladder (paused / warned-then-cleared / paused-without-verification)")
for regime in r["ladder"]:
    for e in ("0.0", "0.5", "1.0"):
        print(regime, e, {t: tuple(round(v[k]["mean"], 3) for k in ("paused", "warned_then_cleared", "paused_without_verification_step"))
                          for t, v in r["ladder"][regime][e].items()})

print("\n== stealth sensitivity: retrained defender vs fully-adapted sellers (evasion 1.0); recall at 1% budget")
for flag, by in r["stealth_retrained_test_evasion_1.0"].items():
    print(f"tunnel flagged as proxy with prob {flag}:", {k: round(v["recall@fpr0.01"]["mean"], 2) for k, v in by.items()})
