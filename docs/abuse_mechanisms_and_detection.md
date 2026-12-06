# Subscription & Quota Abuse: Mechanisms and Detection

This note maps common abuse patterns around discounted AI/SaaS subscriptions and inflated "x3 / x20 quota" offers to the signals a Trust & Safety team can use to detect them, and states exactly which of those signals this repository implements.

> **Scope and honesty note.** The techniques below are generic industry practice for fraud and abuse detection. They are **not** a description of any specific company's internal systems (including Google's), which are not public. This repository trains on the real IEEE-CIS payment dataset, so only the signals that dataset can support are implemented. The rest are documented as design notes and are marked as such.

> **Update.** Resold family-plan seats (the "slot" case) are now implemented as a **simulated** study in [README Part A](../README.md#part-a--detecting-resold-family-plan-slots). The LLM-quota patterns below (request logs, API-key pooling) remain design notes.

## 1. What "x3 / x20 quota" offers usually are

There are two different things behind the same wording:

- **Legitimate higher tiers.** Providers sell official plans with larger usage limits. A seller may simply relabel these as "x5 / x20" for readability.
- **Quota inflation without an official tier.** When the price is far below the official tier and the provider offers no such upgrade for a standard plan, the offer is usually produced by one of these mechanisms:
  1. **Account pooling behind a proxy:** a server holds many subscriptions, trials, or free-credit API keys and rotates each customer request across them, so the customer sees an apparently larger quota.
  2. **Resold high-tier account** acquired through a high-risk payment route (regional price arbitrage, refund/chargeback abuse, stolen or virtual cards).
  3. **Resold organizational access** (workspace or education accounts that carry larger organization-level limits).

## 2. Mechanism → traces → detection → status in this repo

| Mechanism | Observable traces | Detection technique | Status here |
|---|---|---|---|
| Account pooling behind a proxy | Many "personal" accounts sending requests from the same datacenter IP / ASN, identical TLS/HTTP client fingerprints | Cluster accounts by shared network and client fingerprint; flag residential-vs-datacenter mismatch | **Design only.** IEEE-CIS has no raw IP, ASN, or TLS data |
| Account pooling behind a proxy | Conversation context is continued by a *different* account seconds later (same long prompt prefix, new account) | Hash the shared context prefix and link the accounts that continue the same text | **Design only.** Needs LLM request logs |
| One high-tier account shared by many people | Parallel sessions on unrelated topics or languages, no sleep gap, 24/7 activity | Concurrency of sessions, per-account circadian profile (hours with activity), topic/language consistency | **Partial.** Circadian features exist (`hour_of_day`, `hour_sin`, `hour_cos`, `is_offpeak_utc_5_10`). Concurrency and content signals need session logs |
| Trial / free-credit farming | Accounts created from the same device, IP range, email pattern, virtual phone number, or prepaid card BIN | Entity graph linking account ↔ card holder ↔ device; connected components; risk propagation | **Implemented** in `src/slotwatch/features/graph.py` |
| Risky payment route | Card country differs from billing region, anonymous email domains, unusual cents (currency conversion), amount spikes | Payment-mismatch and amount features | **Implemented** in `src/slotwatch/features/behavioral.py` |
| Burst usage | Many transactions per card/account/device in a short window | Strictly past-only sliding-window velocity (1 h, 24 h), seconds since previous event | **Implemented** in `src/slotwatch/features/behavioral.py` |

## 3. What the repository implements, precisely

- **Velocity (causal).** Per card, account, and device: counts in the previous 1 h and 24 h, and seconds since the previous event. A unit test proves that removing future rows does not change any earlier row's features.
- **Entity graph (`NetworkX`).** Nodes are accounts, card holders (card fingerprint plus billing address), and specific devices. Generic devices (shared by more than 15 accounts) and bank-wide card holders (more than 25 accounts) are pruned as supernodes, so unrelated customers are not merged into one giant component. On the real training split this produced small, dense rings (for example 4–7 accounts with 65–92% fraud rate) instead of a single 53k-account component.
- **Label-leak safety.** Graph topology and the Empirical-Bayes prior risk are fit on the training split only. Validation and test rows are projected onto the frozen training graph. A test flips all validation and test labels and asserts that no feature changes.
- **Naming caveat.** The feature `graph_shared_cards_on_device` counts the distinct *accounts* linked to a device in the training graph; the name is kept for compatibility with saved feature tables.

## 4. Why detection must avoid false positives

Locking a legitimate customer costs far more than missing one abusive trial account, and several legitimate situations look like abuse:

- A company with many employees behind one office IP.
- Developers using a VPN or a cloud-hosted client.
- A real family with members in different cities.

For this reason the decision layer (`src/slotwatch/decision/policy.py`) has three tiers rather than a binary block:

| Tier | When | Action |
|---|---|---|
| `ALLOW` | Low risk score | Normal service |
| `CHALLENGE` | Medium score, or a legitimate-but-unusual pattern | Step-up verification (re-verify session, phone, or payment), optional rate limit |
| `SUSPEND` | Very high score plus strong ring/graph evidence | Temporary suspension and review |

Evaluation uses `Recall @ FPR ≤ 0.5%` and PR-AUC instead of accuracy: on the real test split, always predicting "legitimate" already scores about 96.5% accuracy while catching 0% of fraud.

## 5. Measured results (real IEEE-CIS data, temporal split)

Setup: 70/15/15 chronological split. The validation split drives early stopping, ablations, and thresholds; the test split is scored once. Entity-risk features use only strictly earlier, label-delayed (assumed 7 days) **train** labels, so a row never sees its own label (unit-tested).

**Test split**

| Model | PR-AUC (95% day-block CI) | Recall at validation-chosen SUSPEND threshold | Actual clean-user FPR |
|---|---|---|---|
| Allow-all | 0.035 (prevalence) | 0% | 0% |
| Rule baseline (fixed weights) | 0.102 [0.083, 0.125] | 4.5% | 0.74% |
| LightGBM | **0.546** [0.500, 0.590] | **43.4%** | **0.72%** |

- The SUSPEND threshold was set on validation for a 0.5% FPR budget but realised **0.72%** on test, so the budget was **not met** (a threshold chosen on one period drifts on the next). With a threshold chosen on the test labels themselves (not deployable), recall at exactly 0.5% FPR is 40.0%.
- With the CHALLENGE tier added, any-action recall is 63.7% at 3.1% of clean users challenged.
- Under the *assumed* cost model in `configs/ieee_cis.yaml` (not facts about any company), the LightGBM policy costs 37% less than allow-all, while the rule baseline costs 10% more. These dollar figures depend entirely on the assumed costs; no sensitivity analysis was run.
- Seed-to-seed spread of test PR-AUC is about 0.002 (3 seeds); the day-block bootstrap interval is much wider.

**Validation ablations** (mean ± std over 2 seeds; differences smaller than about 0.005 are not distinguishable from noise)

| Feature set | Val PR-AUC |
|---|---|
| Full (92 features) | 0.621 ± 0.003 |
| − graph features | 0.617 ± 0.003 |
| − velocity features | 0.625 ± 0.000 |
| − entity-history risk | 0.604 ± 0.002 |
| − graph − entity-history | 0.558 ± 0.000 |
| Vesta raw columns only (58) | 0.562 ± 0.001 |
| Engineered features only (34, no raw) | 0.325 ± 0.000 |

What this does and does not show:

- **The provider's raw masked columns carry most of the signal.** Engineered features alone reach 0.325; raw columns alone reach 0.562.
- **The engineered gain over raw comes from linkage and label history, not velocity.** Removing graph *and* entity-history features drops the model to the raw-only level (0.558 vs 0.562), and velocity features add nothing measurable (removing them is not worse). Velocity may be weak here because IEEE-CIS has no true card or account ID, so entities are only proxies; this explanation is a hypothesis and was not tested.
- **Graph topology is not separable from simple entity history.** Removing either one alone costs little, removing both costs a lot, so each can substitute for the other. The data supports "linking entities and using their confirmed-fraud history helps", not "the graph structure specifically helps".
- **Label delay matters.** Full-model validation PR-AUC was 0.602 with no delay, 0.623 with 7 days, and 0.593 with 30 days. The encoder never uses validation/test labels, so at evaluation time features can only be staler than in production; why zero delay is worst was not isolated.

## 6. Telemetry that would be needed for LLM-quota abuse specifically


The rows marked "design only" above require data the public IEEE-CIS dataset does not contain. A production system would need, per request:

- Account ID, plan tier, payment fingerprint (hashed), signup timestamp.
- Client IP and ASN class (residential / datacenter / VPN), TLS/HTTP client fingerprint, device fingerprint.
- Hashed prefix of the conversation context, detected language and coarse topic, request timestamps and concurrency.

With such logs, the same graph extractor can be reused by adding `IP subnet`, `ASN`, and `context-prefix-hash` as node types.
