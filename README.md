# slotwatch

> How can a platform notice that seats in a family plan are being **resold to strangers**? A simulated study of the signals (with an honest "what if sellers adapt?" stress test), plus a real-data payment-fraud pipeline built on the public IEEE-CIS dataset.

**Why "slotwatch"?** In subscription abuse, a *slot* is a seat in a shared plan (for example one member of a family plan) that a reseller sells on to strangers. This repository has two parts:

| | Part A: resold family-plan slots | Part B: card-payment fraud |
|---|---|---|
| Data | **Simulated** platform (no real logs of this kind are public) | **Real** public data: IEEE-CIS (Vesta) |
| Question | Which signals reveal resold seats, which survive when sellers adapt, and who gets wrongly flagged? | How well can transactions be scored, explained and turned into actions, evaluated honestly over time? |
| Where | [Part A](#part-a--detecting-resold-family-plan-slots) | [Part B](#part-b--card-payment-fraud-on-real-data) |

This README explains **every algorithm and every piece of code**, and defines technical terms where they first appear (Part B also has a [glossary](#2-plain-language-glossary)). You do not need prior fraud-detection knowledge.

> **What this project is not.** It is **not** Google's system, and it does **not** show how Google detects resold slots. Google has not published its signals, thresholds or models. Part A takes the rules Google *does* state publicly, turns each one into a measurable signal, and tests those signals on a **made-up** platform whose every assumption is written in code ([`simulator.py`](src/slotwatch/household/simulator.py)). Good scores there show that the signals work *under those assumptions*; they say nothing about the accuracy of any real system.

---

## Contents

- [Part A: detecting resold family-plan slots](#part-a--detecting-resold-family-plan-slots)
  - [A1. What is publicly known](#a1-what-is-publicly-known)
  - [A2. From a rule to a measurable signal](#a2-from-a-rule-to-a-measurable-signal)
  - [A3. The simulated platform](#a3-the-simulated-platform)
  - [A4. How the detector works](#a4-how-the-detector-works)
  - [A5. Results](#a5-results)
  - [A6. What Part A does not show](#a6-what-part-a-does-not-show)
  - [A7. Run it](#a7-run-it)
- [Part B: card-payment fraud on real data](#part-b--card-payment-fraud-on-real-data) (sections 1 to 10)

---

## Part A — Detecting resold family-plan slots

### A1. What is publicly known

These are the *stated* rules for Google family groups and YouTube Premium Family, as I could confirm them from web search summaries of Google's help pages. **Verify them on the official pages** ("Google Family Group" and "YouTube Premium family plan" help articles) before relying on them; wording and details change.

| Public rule | Meaning |
|---|---|
| A family group has at most **6 members** (1 manager + 5) | Seats are limited |
| All members must be in the **same country** | Country is an account setting |
| YouTube Premium Family: members should live in the **same household** as the manager | Residence is checked, not only declared |
| If a member fails the household check, the manager is notified, the member gets a **notice (about 14 days)**, and then benefits are **paused** | A notice-then-pause *ladder*, not an instant ban |
| An account can switch family groups only **once per 12 months** | Limits seat-hopping |
| Selling or buying seats violates the terms of service; groups can be terminated | Commercial resale is explicitly unwanted |

**Not public:** which signals are used, how they are combined, any threshold, and any accuracy. Everything about *how* detection might work below is a design hypothesis.

### A2. From a rule to a measurable signal

| Behaviour of a resold seat | Signal a platform could compute | Code family |
|---|---|---|
| Seats outside the declared country | Number of account countries in the group | `policy_literal` |
| Buyer lives somewhere else | Share of members who sleep in the manager's **city** | `geo_city` |
| Buyer is not in the family's home | Share of members whose night-time **home network** matches the group's | `geo_cell` |
| Seller does not live in the plan | Manager's share of all check-ins is tiny | `geo_cell` |
| Buyers pay for ~1 month, then are replaced | Many departures; typical stay near 30 days | `dynamics` |
| Seller orchestrates the sale | Members join within hours of the invite; joins cluster | `dynamics` |
| Seller creates fresh accounts in bulk | Very young accounts; same devices in several groups; proxy/VPN traffic | `account_device` |
| One seller runs many groups | Groups linked by a shared payment card or device | `operator_graph` |

### A3. The simulated platform

A fake platform with **20,000 family groups**, observed for 60 days (the detector scores each group on day 60). A hidden ground-truth label says whether a group is resold; the detector never sees it ([a test proves features do not read it](tests/test_household.py)).

- **A tiny world.** 5 countries x 20 cities x 400 **cells**. A *cell* stands for one home network (a Wi-Fi / IP block); two check-ins from the same cell mean "same home network".
- **Honest groups (95%, 19,000).** Ordinary households (13,651 in the example platform used for these counts), plus six *look-alike* types that resemble abuse but are **not** commercial resale: student living away (1,549), traveller abroad (921), relative in another city (781), adult child in another flat of the same city (1,158), VPN user (560), rotating roommates (380).
- **Resold groups (5%, 1,000).** Run by *sellers* who may own several groups (heavy-tailed, up to 12). Two kinds: **marketplace** (693; real strangers buy a seat, usually for about a month, 25% of them from the seller's own city) and **farmed** (307; fresh bulk-made accounts that reuse a small pool of devices).
- **Events, not hand-made columns.** The simulator emits membership records and ~2.2 million device check-ins (account, day, cell, night?, proxy-flagged?). All features are computed from these events.

**Evasion.** A knob `evasion` in [0, 1] is the probability that a seller adapts to detection: buyers **tunnel traffic through the manager's own home router** (their traffic then appears on the manager's exact home network unless the platform flags the tunnel as proxy), joins and churn are staggered, the manager behaves like a normal user, and farmed accounts are aged and given their own devices. The share of tunnels the platform flags as proxy is an assumption (30% by default; swept down to 0% below).

### A4. How the detector works

1. **Group home network.** For each current member, find the cell where most of their **night-time, non-proxy** check-ins happen (the mode). The group's home network is the most common member cell (the manager breaks ties). Proxy-flagged check-ins are ignored, as a defender would.
2. **Signals per group** ([`features.py`](src/slotwatch/household/features.py), 25 features in 6 families, table in A2). Example: `frac_members_at_group_home` = share of non-manager members whose night cell equals the group's home network.
3. **Seller rings with a graph.** Build a graph whose nodes are groups, devices and payment cards; connect a group to each device and card it uses. A **connected component** (a set of nodes reachable from each other) is one seller ring; `component_groups` is how many groups it holds. Devices appearing in more than 20 groups are skipped (a **supernode**: generic hardware that would glue unrelated groups together).
4. **Model.** One small **LightGBM** (gradient-boosted decision trees) per signal family, one on all signals, and six "all signals minus one family" models. Validation is used only to stop training early.
5. **No ring leaks across splits.** Train and validation are split **by connected component**, so a seller never appears on both sides.
6. **Thresholds from validation.** The score cut-off is chosen so that at most 1% of *honest* validation groups are flagged (the **budget**; the same idea as Part B), then applied unchanged to fresh test platforms. The tables report **recall** (share of resold groups caught) at that cut-off, and the realised honest flag rate.
7. **Notice-then-pause ladder** (copying the *public* shape of YouTube's process). Very high score: pause. Medium score: notice and re-verification; failing it pauses. The re-verification pass rates are **assumptions** ([`LadderAssumptions`](src/slotwatch/household/detector.py)).

### A5. Results

Everything below is on **simulated** data: 3 simulation seeds, 20,000 groups per platform, fresh test platforms never used for training or thresholds. Error bars in the figure are one standard deviation across seeds; for the all-signals model they reach about ±0.2 at high evasion, so read curves as shapes, not exact values. Reproduce with [`scripts/run_family_study.py`](scripts/run_family_study.py); raw numbers in `artifacts/family_plan/results.json`.

![Recall vs seller adaptation, by signal family](docs/figures/evasion_curves.png)

**Recall at a 1% honest-group budget** (0 = no seller adapts, 1 = all adapt):

| Signals used | Defender trained on non-adapting sellers: evasion 0 | ... evasion 1 | Defender retrained against half-adapted sellers: evasion 1 |
|---|---|---|---|
| Declared country only (`policy_literal`) | 0.14 | 0.14 | 0.14 |
| City-level location | 0.62 | 0.15 | 0.17 |
| Exact home network | 0.99 | 0.04 | 0.37 |
| Join / churn timing | 0.89 | 0.26 | 0.49 |
| Account age, devices, proxy | 0.67 | 0.34 | 0.91 |
| Seller ring (cards, devices) | 0.46 | 0.37 | 0.36 |
| **All signals** | **1.00** | **0.31** | **1.00** |
| All signals minus exact home network | 0.99 | **0.71** | 1.00 |

What this shows, and how sure to be:

1. **The public rules alone catch very little.** Checking only the declared country finds 14% of resold groups, because sellers mostly pick buyers in the right country. *(Follows directly from the assumed 94% same-country buyers.)*
2. **If sellers do not adapt, the exact home network is almost a complete detector (0.99).** City-level location is much weaker (0.62) because some buyers live in the seller's city and some honest members live elsewhere. *(Depends on the clean assumption that honest households share one home network.)*
3. **A single strong signal is a trap.** Once sellers tunnel through the manager's home router, the exact-home-network signal collapses from 0.99 to 0.04. The model trained with that signal available also collapsed (all signals: 0.31), and a model **without** it kept 0.71: it had been forced to learn weaker but more robust signals (timing, accounts, devices). This is a general lesson (a model leans on its easiest signal) and not specific to this simulator, but the sizes are simulator-specific.
4. **Retraining recovers detection, if the platform can see the tunnel.** Retrained against half-adapted sellers, all signals reach 1.00 even at full adaptation, but mostly through the proxy-flag share in `account_device`. If tunnels are almost never flagged, this falls:

![Retrained detection when tunnels are rarely flagged as proxy](docs/figures/stealth_sensitivity.png)

   With the tunnel flagged 30% / 10% / 0% of the time, the retrained all-signals model catches **1.00 / 0.99 / 0.85**. The 0.85 is the floor in this simulator: the part that does not depend on spotting the tunnel (timing, account, device, ring signals).
5. **Honest look-alikes are the real cost.** At the 1% budget (defender trained on non-adapting sellers, evasion 0), the share of each honest type flagged:

![Share of honest group types wrongly flagged](docs/figures/honest_lookalikes.png)

   | Honest type | Flagged | Honest type | Flagged |
   |---|---|---|---|
   | Ordinary household | 0.4% | Student living away | 2.6% |
   | Traveller | 0.5% | Relative in another city | 2.7% |
   | VPN user | 0.5% | Adult child, same city | 3.2% |
   | | | **Rotating roommates** | **7.8%** |

   Roommates are hit hardest because quick invites and frequent departures look like resale. After the defender is retrained to catch tunnels, **VPN users** become the casualty: about 40% of them cross the notice threshold (3% budget) and 11% are paused after the assumed verification step, because VPN traffic looks like a tunnel. Catching one evasion creates a new false-positive population.
6. **A verification step spares most honest users, and lets spoofers through.** (This item uses the ladder thresholds: notice above the 3% honest-group budget, immediate pause above 0.3%.) With the *assumed* pass rates, the defender trained on non-adapting sellers, and no adaptation: flagging alone would hit ordinary households 1.4% of the time; with notice-then-verify only 0.1% end up paused (1.3% are warned, then cleared). Roommates drop from 13.6% to 3.9% paused, relatives in other cities from 12.6% to 9.8% (they fail verification, which is correct, since they really are outside the household). When **all** sellers tunnel, buyers who spoof the location pass verification: only 16.7% of marketplace groups end up paused, 22.3% are warned and then cleared. Verification therefore protects honest users and weakens against adaptive sellers.

### A6. What Part A does not show

- **Not Google's accuracy or method.** No real family-group logs exist here. Every rate (5% resale, 94% same-country buyers, 30-day stays, how often tunnels are flagged, verification pass rates) is an assumption made by the author. Change them and the numbers change; the *comparisons* (which signals fail first) are the part worth testing on real data.
- **Clean-world recall of 1.00 is a statement about the simulator.** In real data home networks are noisy (carrier-grade NAT, changing IPs, mobile data), so expect far lower numbers.
- **Sellers adapt only along the axes coded here.** Real sellers have other options (aged accounts at scale, residential proxies, rotating payment methods, legitimate-looking family stories).
- **No cost model in Part A.** The dollar assumptions in Part B were not reused here.
- **Honest look-alike shares are guesses** (e.g. 8% students away). The *ranking* of who is hurt is more meaningful than the percentages.
- **Threshold stability.** Thresholds were stable across fresh simulated platforms because the honest population does not drift here; Part B shows that real data drifts and budgets are missed.

### A7. Run it

```bash
python scripts/run_family_study.py --seeds 3     # ~3 minutes, writes artifacts/family_plan/results.json
python scripts/show_family_results.py            # plain-text tables of every number above
python scripts/make_family_figures.py            # redraws docs/figures/*.png
pytest tests/test_household.py -q
```

Files: [`simulator.py`](src/slotwatch/household/simulator.py) (the fake platform), [`features.py`](src/slotwatch/household/features.py) (25 signals + seller-ring graph), [`detector.py`](src/slotwatch/household/detector.py) (model, thresholds, ladder), [`run_family_study.py`](scripts/run_family_study.py) (the experiment).

---

## Part B — Card-payment fraud on real data

Part B is the original study: score card transactions for fraud on the real **IEEE-CIS** dataset (from the payments company Vesta), explain each score, and turn scores into actions (`ALLOW` / `CHALLENGE` / `SUSPEND`). It matters to Part A only as motivation: resale operations can involve stolen cards or trial abuse, but **that link is not measured here**, since neither dataset contains both. Part B's sections are numbered 1 to 10.

1. [Results at a glance](#1-results-at-a-glance)
2. [Plain-language glossary](#2-plain-language-glossary)
3. [The data](#3-the-data)
4. [How the pipeline fits together](#4-how-the-pipeline-fits-together)
5. [The algorithms, step by step](#5-the-algorithms-step-by-step)
6. [Detailed results and what they do and do not show](#6-detailed-results-and-what-they-do-and-do-not-show)
7. [The analyst dashboard](#7-the-analyst-dashboard)
8. [Code map](#8-code-map)
9. [How to run it](#9-how-to-run-it)
10. [Limitations and honest caveats](#10-limitations-and-honest-caveats)

---

## 1. Results at a glance

All numbers are on the **held-out test period** (the latest 15% of transactions in time), with decision thresholds chosen on an earlier **validation** period. Each configuration was run once on test.

| | PR-AUC (95% CI) | Fraud caught by `SUSPEND` | Clean users wrongly suspended |
|---|---|---|---|
| Do nothing ("allow-all") | 0.035 (just the fraud rate) | 0% | 0% |
| Hand-written rules | 0.102 [0.083, 0.125] | 4.5% | 0.74% |
| **LightGBM scorer (this project)** | **0.546** [0.500, 0.590] | **43.4%** | **0.72%** |

What matters more than the headline:

- **The false-positive budget was missed.** The suspend threshold was set to wrongly flag at most 0.5% of clean users on validation; on the test period it flagged **0.72%**. This held at every budget tried (see [section 6.4](#64-threshold-drift-the-budget-did-not-hold)).
- **Most of the signal comes from the data provider's own masked columns**, not from the features built here. The gain from this project's engineered features comes from *linking entities and using their past confirmed-fraud history*, not from velocity features ([section 6.2](#62-which-features-actually-help-ablation)).
- **The "saves 37% of cost" figure depends entirely on assumed business costs.** It flips to a *loss* somewhere between an assumed \$120 and \$500 per wrongful suspension ([section 6.5](#65-cost-sensitivity)).

---

## 2. Plain-language glossary

Terms are grouped by topic. Each one is used in the rest of the README.

### The problem

- **Trust & Safety (T&S):** the teams and systems that protect an online service and its users from harm: fraud, scams, fake accounts, abuse of the rules.
- **Fraud vs abuse:** *fraud* is gaining money by deception (e.g. paying with a stolen card). *Abuse* is breaking a service's rules (e.g. reselling accounts). Detection methods overlap a lot.
- **Chargeback:** a customer disputes a card charge with their bank and the money is taken back from the merchant. Confirmed fraud is often only learned through chargebacks, which arrive **days to weeks** after the transaction.
- **Label:** the correct answer for a training example (`isFraud` = 1 for fraud, 0 for clean). **Ground truth** means the labels we treat as correct.
- **Prevalence / base rate:** how common the rare class is. Here about 3.5% of transactions are fraud.

### Errors and how to measure them

- **False positive (FP):** a clean transaction wrongly flagged as fraud (an innocent customer gets blocked). **False negative (FN):** fraud we missed.
- **FPR (false-positive rate):** share of *clean* transactions that get flagged. `FPR = FP / (all clean)`. A "0.5% FPR budget" means: wrongly flag at most 1 in 200 clean transactions.
- **Recall (a.k.a. true-positive rate):** share of *fraud* that we catch. `Recall = caught fraud / all fraud`.
- **Precision:** of everything we flagged, the share that really is fraud.
- **Accuracy trap:** with 3.5% fraud, a "model" that says *everything is clean* is 96.5% accurate while catching **0%** of fraud. Accuracy is therefore **not used** anywhere here.
- **Threshold:** the score above which we take action. Raising it flags less (fewer FP, lower recall).
- **PR-AUC (area under the precision-recall curve):** one number summarising precision vs recall over all thresholds. A useless random scorer gets the fraud rate (0.035 here); a perfect one gets 1.0. Computed with scikit-learn's `average_precision_score`. Preferred over accuracy for rare events.
- **ROC-AUC:** the probability that a randomly chosen fraud gets a higher score than a randomly chosen clean transaction (0.5 = random, 1.0 = perfect). Less informative than PR-AUC when the positive class is rare.
- **Recall @ FPR budget:** "how much fraud do we catch if we allow ourselves to wrongly flag at most X% of clean users?" This is the operating-point metric used here.
- **Confidence interval (CI) and bootstrap:** a CI is a plausible range for a measured number. A *bootstrap* estimates it by re-measuring on many random resamples of the data. We resample **whole days** (a *block bootstrap*), because transactions from the same day are not independent.
- **Seed:** the starting value of a random-number generator. Training with different seeds gives slightly different models; the spread across seeds measures how much a result is just luck.

### Data splitting and leakage

- **Temporal split:** train on the *earliest* data, validate on the next period, test on the *latest*. This mimics real deployment (the future is unseen). A random split would let the model learn from events that happen *after* some test events, making results look better than they would be live.
- **Train / validation / test:** *train* fits the model; *validation* is for decisions such as when to stop training and where to set thresholds; *test* is the final exam, scored once.
- **Data leakage:** any way the model sees information it could not have at prediction time (for example, a feature that secretly contains the row's own label). Leakage makes results look great and then collapse in real use. A large part of this project's code exists to prevent it.
- **Label delay:** the lag before a label becomes known (see chargeback). A feature built from labels must not use a label that would not have arrived yet.
- **Concept drift:** the data changes over time (fraudsters change tactics, traffic mix changes), so a model or threshold fitted on the past can become stale.

### Features

- **Feature:** an input column the model uses.
- **Velocity:** how many times something happened in a recent window (e.g. "this device was used 5 times in the last hour").
- **Circadian:** related to the 24-hour daily cycle. Real customers sleep; fraud often does not follow that pattern.
- **Entity:** a thing we track over time: a card, an account, a device.
- **Masked column:** a column whose name and meaning the data provider hid. Here `C1..C14`, `D1..D15`, `M1..M9`, `id_*`, `V*`. Only the *family* is documented (counts, time-deltas, match flags).
- **Categorical feature:** a feature that is a label, not a quantity (e.g. device type). Encoded here as integers.

### Graph

- **Graph:** nodes (things) joined by edges (relationships). Here the nodes are accounts, card holders and devices.
- **Connected component:** a group of nodes that are all reachable from one another through edges. A component of several accounts sharing devices/cards is a candidate **fraud ring** (a coordinated group).
- **Supernode:** a node connected to a huge number of others, such as a very common device description (`Windows 10 + Chrome 1920x1080`). It would wrongly glue unrelated people into one giant group, so it is removed (**pruned**).

### Modelling and explaining

- **Decision tree:** a flowchart of yes/no questions on features that ends in a score.
- **Gradient boosting / LightGBM:** build many small trees one after another, each one correcting the mistakes of the ones before. **LightGBM** is a fast, widely used implementation.
- **Early stopping:** stop adding trees once the validation score has not improved for a set number of rounds (100 here), to avoid memorising the training data (**overfitting**).
- **Log-odds (logit):** `log(p / (1 - p))` for a probability `p`. It is the model's raw score before being squashed into a probability. It adds up nicely, which is why explanations are expressed in log-odds.
- **SHAP / TreeSHAP:** SHAP assigns each feature a fair share ("Shapley value", borrowed from game theory) of how much it pushed one prediction up or down. **TreeSHAP** is an exact, fast algorithm for tree models; LightGBM has it built in. Property used here: *the per-feature shares plus a base value add up exactly to the raw score* (this is unit-tested).
- **Reason code:** a short human-readable explanation attached to a decision ("flagged mainly because feature X").
- **Ablation:** removing one component and re-measuring, to see how much it actually contributed.
- **Calibration:** whether a predicted 30% really corresponds to ~30% of cases being fraud.
- **Empirical-Bayes smoothing:** a way to estimate a rate from few observations without being fooled by luck: blend the observed rate with a prior rate, weighted by how much evidence there is (details in [5.6](#56-delayed-past-only-entity-risk-the-leak-fix)).

### Decisions and cost

- **Action tiers:** `ALLOW` (do nothing), `CHALLENGE` (ask for extra verification such as a one-time code), `SUSPEND` (stop the transaction/account pending review). A middle tier exists because wrongly blocking a good customer is costly.
- **Alert rate:** the share of all traffic that gets flagged.
- **Break-even:** the point where a policy stops being cheaper than doing nothing.

### Files and tooling

- **Parquet / ZSTD:** a compact column-based file format and a lossless compression method. About 710 MB of CSV becomes about 60 MB.

---

## 3. The data

**IEEE-CIS Fraud Detection**, real e-commerce payment data released by the payments company Vesta for a public competition. This project downloads a public mirror ([`aliceczr/ieee-fraud-detection`](https://huggingface.co/datasets/aliceczr/ieee-fraud-detection) on Hugging Face). The repository does **not** contain the data; check the original competition terms before redistributing it.

| Table | Rows | What is in it |
|---|---:|---|
| `train_transaction` | 590,540 | one row per payment: `TransactionID`, `isFraud`, `TransactionDT` (seconds since a reference time), `TransactionAmt`, `ProductCD`, `card1..card6`, `addr1/addr2`, `dist1/dist2`, `P_emaildomain` / `R_emaildomain` (payer / recipient email), plus masked `C*`, `D*`, `M*`, `V*` |
| `train_identity` | 144,233 | device and session facts for some payments: `DeviceType`, `DeviceInfo`, `id_30` (operating system), `id_31` (browser), `id_33` (screen size), `id_12..id_38` |

Facts measured on this data:

- 20,663 of 590,540 transactions are fraud (**3.50%**), spanning **182 days**.
- This project uses 58 of the provider's raw columns; the `V*` columns and several `id_*` columns are not used.
- Only about a quarter of transactions have an identity record. The rest have no device information.
- There is **no real account ID and no IP address**. "Account", "card holder" and "device" are therefore *proxies* built from the columns that exist (see [5.2](#52-entity-keys)).
- `card1..card6` are masked. They behave like card-type descriptors shared by many unrelated customers: in an early version of the graph, linking on them alone produced a single component of **53,420 accounts**, which is why the graph needs pruning ([5.5](#55-the-entity-graph-with-networkx)).

**Splits** (chronological, no overlap in time):

| Split | Rows | Days | Fraud rate | Used for |
|---|---:|---:|---:|---|
| Train (70%) | 413,378 | 119.8 | 3.52% | fitting the model and the graph |
| Validation (15%) | 88,581 | 31.4 | 3.43% | early stopping, ablations, thresholds |
| Test (15%) | 88,581 | 30.8 | 3.48% | final scoring, once |

---

## 4. How the pipeline fits together

```text
raw CSV  ->  Parquet  ->  chronological split (train | val | test)
                                   |
        +--------------------------+---------------------------+
        |                          |                           |
  velocity & payment         entity graph (NetworkX)     delayed entity risk
  features (5.3, 5.4)        fit on TRAIN only (5.5)     TRAIN labels, past-only (5.6)
        |                          |                           |
        +--------------+-----------+---------------------------+
                       v
        92 features = 34 engineered + 58 raw provider columns (5.7)
                       v
          LightGBM scorer, early stopping on validation (5.8)
                       v
        score  ->  thresholds from validation  ->  ALLOW / CHALLENGE / SUSPEND (5.11)
                       |
                       +-> TreeSHAP reason codes (5.9)
                       +-> evaluation and drift/cost analysis (5.10, 6)
                       +-> analyst dashboard (7)
```

The 92 features are: **34 engineered here** (21 payment/velocity/circadian + 5 graph structure + 8 entity-risk) and **58 raw columns** from the provider.

---

## 5. The algorithms, step by step

### 5.1 Chronological split

[`src/slotwatch/data/loader.py`](src/slotwatch/data/loader.py), `temporal_split`

Sort every transaction by `TransactionDT`, cut at 70% and 85%. The first slice trains, the second validates, the last tests. A unit test asserts that the maximum time of each slice is not later than the minimum time of the next.

### 5.2 Entity keys

[`src/slotwatch/features/behavioral.py`](src/slotwatch/features/behavioral.py), `add_entity_keys`

Because there is no real card/account/device ID, three **composite keys** are built by joining columns into one string:

| Key | Built from | Meaning |
|---|---|---|
| `card_uid` | `card1..card6` | a card-type descriptor (shared by many people; a proxy, not a unique card) |
| `account_uid` | `card_uid` + `addr1` (an address code) + `P_emaildomain` | an approximate "customer" |
| `device_fp` | `DeviceInfo` + `id_30` (OS) + `id_31` (browser) + `id_33` (screen) | a device fingerprint; `no_device` if all four are empty |

All later features are only as good as these proxies. Imperfect entities are one plausible reason the velocity features turned out weak ([6.2](#62-which-features-actually-help-ablation)); that explanation was **not tested**.

### 5.3 Velocity features (strictly past-only)

[`behavioral.py`](src/slotwatch/features/behavioral.py), `_sliding_window_counts_and_stats`

**Goal:** for every transaction, count how many *earlier* transactions the same card / account / device had in the last 1 hour and 24 hours, and how many seconds passed since its previous one.

**Why it matters:** bursts are typical of card testing and shared accounts.

**How it is computed efficiently.** Rows are already in time order. For each entity, a *two-pointer sliding window* is moved forward through its own events: the left pointer advances while the oldest event is older than the window.

```python
for j in range(1, length):               # j-th event of this entity
    tj = t_grp[j]
    while t_grp[left_1h] < tj - 3600:    # drop events older than 1 hour
        left_1h += 1
    cnt_1h[pos] = j - left_1h            # events strictly before j and inside the window
    delta_t[pos] = tj - t_grp[j - 1]     # seconds since previous event
```

`j - left_1h` counts only events **before** `j`, so a row never counts itself or anything later. Total work is proportional to the number of rows (each pointer only moves forward) instead of comparing every pair.

**Worked example.** Card X has events at t = 1000 s, 1200 s and 90,000 s. For the third event: 1-hour count = 0, 24-hour count = 0 (89,000 s > 86,400 s), seconds-since-previous = 88,800 (against the second event). For the second event: 1-hour count = 1, seconds-since-previous = 200.

**Proof of no future peeking** ([`tests/test_features_and_graph.py`](tests/test_features_and_graph.py)): features computed on the first 4 rows must equal the first 4 rows of the features computed on all rows. If any feature used the future, they would differ. Rows with identical timestamps are ordered by their position, so ties are resolved arbitrarily.

### 5.4 Payment and circadian features

[`behavioral.py`](src/slotwatch/features/behavioral.py), `build_behavioral_features`

| Feature | Plain meaning |
|---|---|
| `log_tx_amt` | amount on a log scale (so \$5 vs \$50 matters as much as \$500 vs \$5,000) |
| `amt_fractional_cents`, `has_nonround_cents` | odd sub-cent amounts, often a sign of currency conversion |
| `amt_vs_card_prior_mean` | this amount divided by the average of the card's *earlier* amounts (spike detector) |
| `email_domain_mismatch` | payer and recipient email domains differ |
| `is_risky_email_domain` | the payer or recipient email domain is on a **hand-picked list of five** (`anonymous.com`, `mail.com`, `protonmail.com`, `outlook.es`, `outlook.com`). The list was chosen by hand and never validated, and it includes ordinary providers; only `anonymous.com` is common (6.3% of payer emails) |
| `billing_foreign_region` | the address code `addr2` is present and differs from the dominant value 87 (87 is about 99% of non-missing rows) |
| `has_identity_log` | device/session information exists for this payment |
| `hour_of_day`, `hour_sin`, `hour_cos` | hour in a 24-hour cycle; sine/cosine make 23:00 and 01:00 "close" |
| `is_offpeak_utc_5_10` | falls in 05:00 to 10:00 UTC |

Note: hours are in the dataset's own (UTC-like) clock. In the training data, 07:00 to 09:00 had about a 10% fraud rate against about 2.2% to 2.5% at 13:00 to 15:00. What causes this was not investigated.

### 5.5 The entity graph with NetworkX

[`src/slotwatch/features/graph.py`](src/slotwatch/features/graph.py), `EntityGraphExtractor`

**Idea:** fraud is often organised. Several "accounts" sharing the same card holder or the same device are suspicious, and a *group* of linked entities can be examined together.

**Construction** (fit on **train only**):

1. Create one **account** node per `account_uid`.
2. Create **card holder** nodes from `card_uid + addr1` (an address code) and link each account to its holder (only when `addr1` is present).
3. Create **device** nodes from `device_fp` and link accounts (and holders) to the device.
4. **Prune supernodes:** a device used by more than **15** distinct accounts, or a holder tied to more than **25** accounts, is dropped. Without this, generic devices and bank-wide card descriptors merge unrelated customers into a giant blob.
5. Find **connected components** with `networkx.connected_components`. Each component gets an ID and a size.

**Graph features** given to the model (no labels used):

| Feature | Meaning |
|---|---|
| `graph_component_size`, `graph_log_component_size` | how many nodes are linked to this transaction's group |
| `graph_shared_cards_on_device` | number of distinct **accounts** linked to this device (the name is historical) |
| `graph_shared_devices_on_card` | number of devices linked to this card holder |
| `graph_is_generic_device` | this device was pruned as a supernode |

**Validation and test rows** are *projected onto the frozen training graph* (looked up; nothing new is added), so the graph never uses later data.

**What it found.** After pruning, small dense groups appear. Among the highest-fraud groups found on the training data, one had 7 accounts and 83 transactions of which 76 (91.6%) were fraud; another had 4 accounts and 42 transactions, 90.5% fraud. These are *descriptive* findings on training labels, not a test result.

**What it did not fix.** The largest component still has about **27,800 nodes**; the graph is not fully clean, and the size feature saturates for transactions inside it.

### 5.6 Delayed past-only entity risk (the leak fix)

[`src/slotwatch/features/risk.py`](src/slotwatch/features/risk.py), `DelayedRiskEncoder`

**The tempting feature.** "What fraction of this card's / holder's / ring's past transactions were fraud?" is very informative. But if it is computed over the whole training set, a **training row's own label is inside its own feature**, so the model learns to read the answer and then fails on validation and test, where the label is absent. An earlier version of this project had exactly this bug; the unit tests written afterwards caught a second, smaller leak (see below).

**The rule used now.** For a row at time `t` on entity `e`, only these labels are known:

> training rows of `e` with `time + delay < t`

- strictly earlier than the row, so it never sees itself;
- shifted by a **label delay** (assumed 7 days) because confirmed fraud arrives late;
- **training labels only**; validation and test labels are never used.

**Smoothing (Empirical-Bayes).** A card seen once, and fraudulent once, should not get a 100% risk. The estimate blends observed and prior rates:

```text
risk = (fraud_count + m * p0) / (events_count + m)      m = 5,  p0 = 0.035 (fixed)
```

Example: 1 fraud out of 1 known event gives `(1 + 5*0.035) / (1 + 5) = 0.196`, not 1.0. With no history the result is the prior `p0`. Crucially `p0` is a **fixed number**, not the average of all labels (that would again let each row depend slightly on its own label; this was the second leak the tests found).

**Fast lookup** with sorted keys and binary search instead of a loop per row:

```python
key = (entity_code << 33) | (time - tmin)       # one sortable integer per event
start = searchsorted(key, entity_code << 33)     # first event of this entity
end   = searchsorted(key, (entity_code << 33) | (time - delay - tmin))   # events older than t - delay
n, fraud = end - start, cum[end] - cum[start]    # prefix sums give counts in O(1)
```

Four entities are tracked (ring `component`, `holder`, `card`, `device`), giving `risk_*` and `hist_n_*` (how many labeled events the estimate rests on).

**Tests** ([`tests/test_risk.py`](tests/test_risk.py)): a row's own label never changes its own feature; a label inside the delay window is not used; unknown entities fall back to the prior.

**Effect of the delay assumption** (validation PR-AUC, one model each): 0 days 0.602, **7 days 0.623**, 30 days 0.593. Why *no* delay is worst was not isolated. One untested guess: features of validation/test rows can only use labels up to the end of training, so very fresh labels in the training features create a mismatch with how stale they are later.

### 5.7 Raw provider columns and categorical encoding

[`src/slotwatch/features/pipeline.py`](src/slotwatch/features/pipeline.py), `build_feature_matrix`

The 58 raw columns (34 numeric, 24 categorical) are kept as they are. Categorical values are turned into integers using a vocabulary learned **from train only**; a value never seen in training becomes `-1`, which LightGBM treats as missing. `build_feature_matrix` also guarantees that velocity features are computed on the chronological concatenation of all splits (so a test transaction sees its genuine earlier history) while everything that uses labels is fit on train only. A test flips every validation and test label and asserts the feature matrices do not change.

### 5.8 The LightGBM scorer

[`src/slotwatch/models/lgbm.py`](src/slotwatch/models/lgbm.py), `train_scorer`

- **Model:** gradient-boosted decision trees for binary classification.
- **Key settings** (fixed in advance, not tuned): learning rate 0.05, 63 leaves per tree, at least 100 rows per leaf, 80% of rows and 80% of features sampled per tree, L2 regularisation 5.
- **Early stopping:** training stops when validation *average precision* has not improved for 100 rounds. Validation is used for **nothing else here** inside training, never test. The deployed model stopped at 1014 trees.
- **Output:** a probability-like score per transaction. It is *not calibrated*: the mean predicted probability on test was 0.028 against an actual rate of 0.035. The score is used for ranking and thresholds, not read as a literal probability.
- **Three seeds** were trained to measure luck; seed 0 is the deployed model. Test PR-AUC across seeds: 0.5475 ± 0.0016.

### 5.9 TreeSHAP reason codes

[`lgbm.py`](src/slotwatch/models/lgbm.py), `contributions` and `reason_codes`

`booster.predict(..., pred_contrib=True)` returns, for each transaction, one number per feature plus a base value. They are in **log-odds** and **add up exactly to the model's raw score** (verified in [`tests/test_models_and_decision.py`](tests/test_models_and_decision.py)). `reason_codes` keeps the top few features that pushed the score **up**, with a human description from `FEATURE_DESCRIPTIONS`.

Example (from a real flagged test transaction): `+2.89 masked count feature C1 [C1 = 191]`, `+0.85 masked count feature C11`, `+0.75 past confirmed-fraud rate on this card (label-delayed)`.

Caveats: this explains **the model**, not the cause of the fraud, and many top reasons are masked provider columns, so they cannot be read as a story.

### 5.10 Metrics, thresholds and the rule baseline

[`src/slotwatch/evaluation/metrics.py`](src/slotwatch/evaluation/metrics.py), [`src/slotwatch/models/baseline.py`](src/slotwatch/models/baseline.py)

**Choosing a threshold for an FPR budget** (`threshold_at_fpr`). Sort the scores of the *clean* transactions from highest to lowest and take the `k`-th, where `k = floor(budget * number_of_clean)`. Flagging `score > that value` flags at most `k` clean transactions. With tied scores the real FPR can only land *below* the budget, never above, on the data used to choose it.

**Block bootstrap.** Resample whole days with replacement, recompute the metric, and take the 2.5th and 97.5th percentiles (`block_bootstrap_ci`).

**Rule baseline.** A hand-written score so the model has something honest to beat: 2 points for product code `C`, 1 for credit cards, 1 for mobile, 1 for off-peak hours, 1 for email mismatch, 1 for an email domain on the hand-picked list above, 0.5 for a foreign billing region, 1.5 each for a device or card burst (3 or more prior uses in the last hour). The weights were fixed in advance and never tuned on any data.

### 5.11 Action tiers and the cost model

[`src/slotwatch/decision/policy.py`](src/slotwatch/decision/policy.py)

Two thresholds define three tiers: score above the suspend threshold -> `SUSPEND`; above the challenge threshold -> `CHALLENGE`; otherwise `ALLOW`. They come from validation FPR budgets (0.5% for suspend, 3.0% for "any action").

**Expected cost** adds up the following, with the amounts being **assumptions** in [`configs/ieee_cis.yaml`](configs/ieee_cis.yaml) and not facts about any company:

- missed fraud (`ALLOW`): lose the full transaction amount;
- fraud that gets a `CHALLENGE`: lose `(1 - 0.75)` of the amount (assuming a challenge stops 75% of fraudsters);
- fraud that is `SUSPEND`ed: lose nothing;
- clean user `SUSPEND`ed: \$120 (support and churn); clean user `CHALLENGE`d: \$2.50 (friction).

The loss counts only the transaction amount, not fees or customer lifetime value.

---

## 6. Detailed results and what they do and do not show

### 6.1 Test results

| Model | PR-AUC [95% CI] | ROC-AUC | Recall at the validation threshold (realised FPR) | Recall at an "oracle" 0.5% FPR |
|---|---|---|---|---|
| LightGBM | 0.546 [0.500, 0.590] | 0.909 | 43.4% (0.72%) | 40.0% |
| Rule baseline | 0.102 [0.083, 0.125] | 0.719 | 4.5% (0.74%) | 2.6% |

("Oracle" means the threshold was chosen on the test labels themselves, which is impossible in practice; it shows what a perfectly transferred threshold would give.)

Tiers on test: LightGBM suspends 1,950 and challenges 3,299 transactions, catching 43.4% of fraud with `SUSPEND` and 63.7% with any action. Clean users hit: 0.72% suspended and 3.12% challenged (**3.84% in total, against a 3.0% budget**).

### 6.2 Which features actually help (ablation)

Validation PR-AUC, mean ± standard deviation over 2 seeds. Differences below about 0.005 are indistinguishable from noise.

| Feature set | # features | Val PR-AUC | Val recall @ 0.5% FPR |
|---|---:|---|---|
| Full | 92 | 0.621 ± 0.003 | 0.461 |
| minus graph features | 85 | 0.617 ± 0.003 | 0.451 |
| minus velocity features | 83 | 0.625 ± 0.000 | 0.458 |
| minus entity-history risk | 86 | 0.604 ± 0.002 | 0.444 |
| minus graph **and** entity-history | 79 | 0.558 ± 0.000 | 0.403 |
| Provider's raw columns only | 58 | 0.562 ± 0.001 | 0.411 |
| Engineered features only (no raw) | 34 | 0.325 ± 0.000 | 0.195 |

What can be concluded:

- **The provider's masked columns carry most of the signal.** Engineered features alone reach 0.325; raw columns alone reach 0.562.
- **The engineered gain (about +0.06 PR-AUC over raw only) comes from entity linkage and past confirmed-fraud history**: removing both returns the model to the raw-only level.
- **Velocity features add nothing measurable.** Possible reasons (imperfect entity keys, or the provider's own `C`/`D` columns already encoding similar information) are hypotheses, not findings.
- **Graph structure is not separable from simple entity history.** Removing either alone costs little, removing both costs a lot, so each can stand in for the other. The data supports "linking entities and using their confirmed-fraud history helps", not "the graph structure itself helps".

### 6.3 Calibration

The model under-predicts on both periods (mean predicted 0.026 on validation vs 0.034 actual; 0.028 on test vs 0.035 actual). The gap is similar in both, so it is a calibration offset, not a drift between periods.

### 6.4 Threshold drift: the budget did not hold

A threshold chosen on validation was applied to the later test period:

| FPR budget | Realised clean-user FPR on test | Ratio | Recall on test |
|---|---|---|---|
| 0.1% | 0.184% | 1.84x | 28.4% |
| 0.5% | 0.717% | 1.43x | 43.4% |
| 1.0% | 1.393% | 1.39x | 50.9% |
| 3.0% | 3.841% | 1.28x | 63.7% |

Three ways to set the 0.5% suspend threshold (all use validation only):

| Method | Test FPR | Test recall | Alert rate |
|---|---|---|---|
| Validation, all days | 0.717% | 43.4% | 2.20% |
| Validation, last 7 days only | 0.728% | 43.5% | 2.22% |
| Alert-rate matched (label-free) | **0.620%** | 42.2% | 2.07% |

*Alert-rate matching* flags the same share of traffic as validation did, using only the test **scores** and no labels. It reduced the miss (0.72% to 0.62%) but did not remove it, and it assumes the true fraud rate is stable.

Week by week on test, with one fixed threshold: realised FPR rose from **0.44%** (week 1) to 0.75%, 0.77%, 0.86% and 0.94% (week 5, a partial week), while the fraud rate in the data also rose from 3.07% to 4.18%. Weekly values carry about ±0.06 points of noise on FPR and ±2 points on recall. **Why** the rate climbs is not established here.

### 6.5 Cost sensitivity

"Cost change vs allow-all" for the LightGBM policy at fixed budgets (0.5% / 3%), by assumed cost of wrongly suspending a clean user and by the share of fraud a challenge stops:

| Wrongful-suspension cost | challenge stops 25% | 50% | 75% | 90% |
|---|---|---|---|---|
| \$30 | -36.3% | -42.5% | -48.7% | -52.4% |
| \$120 *(config default)* | -24.5% | -30.8% | **-37.0%** | -40.7% |
| \$500 | **+25.1%** | +18.8% | +12.6% | +8.9% |
| \$2,000 | +220.9% | +214.6% | +208.4% | +204.7% |

- The headline "-37%" only holds for the assumed \$120. The policy turns into a **net loss** somewhere between \$120 and \$500.
- The rule baseline is worse than doing nothing at \$120 and above.
- Challenge friction matters less: at \$2.50 per challenge the change is -37.0%; at \$25 it is -24.2%.

**Budgets chosen to minimise cost** (validation), then scored on test, for the default \$120 and 75% challenge effect: the search picked a 0.10% suspend budget, and the result on test was **-54.7%** (against -37.0% for the fixed 0.5% budget). At a \$2,000 wrongful-suspension cost the validation gain (-47.6%) shrank to -18.9% on test, so optimised budgets are more fragile when false positives are expensive. The search picked the largest "any action" budget it was allowed to try (12%), so the true optimum may lie beyond it.

---

## 7. The analyst dashboard

[`app/dashboard.py`](app/dashboard.py), a Streamlit app (Streamlit builds web apps from Python scripts).

```bash
streamlit run app/dashboard.py
```

| Tab | What it shows |
|---|---|
| **Policy** | fraud caught, clean users wrongly suspended and flagged **against the budget (with a warning when it is exceeded)**, cost against doing nothing, a **break-even** estimate for the wrongful-suspension cost, tier counts and a cost breakdown. Sliders: both FPR budgets, how thresholds are set (validation labels or label-free alert-rate matching), and the three assumed costs |
| **Threshold drift** | realised FPR per test week against the budget, plus a weekly table |
| **Investigate a transaction** | pick a tier, then a transaction: score, action, amount, a TreeSHAP bar chart of reasons, and a drawing of the linked accounts/card holders/devices in the training graph |
| **About & limits** | the caveats in [section 10](#10-limitations-and-honest-caveats) |

How it was checked: the app was run headlessly with Streamlit's `AppTest`, moving every slider, switching the threshold method, viewing all three tiers and selecting individual cases. No exception occurred and the headline numbers matched the offline analysis. It was **not** inspected visually in a browser.

---

## 8. Code map

| Path | Role |
|---|---|
| `configs/ieee_cis.yaml` | splits, label delay, pruning limits, FPR budgets, **assumed** costs, seeds |
| `scripts/download_data.py` | downloads the CSV to `data/raw/`, writes Parquet to `data/processed/` |
| `scripts/train_guard.py` | builds features, runs ablations, trains seeds, scores test once, saves artifacts |
| `scripts/analyze_policy.py` | threshold-drift and cost-sensitivity analysis |
| `app/dashboard.py` | the analyst console |
| `src/slotwatch/data/loader.py` | loading, joining, chronological split |
| `src/slotwatch/features/behavioral.py` | entity keys, velocity, payment and circadian features |
| `src/slotwatch/features/graph.py` | NetworkX entity graph and its features |
| `src/slotwatch/features/risk.py` | delayed, past-only entity risk |
| `src/slotwatch/features/pipeline.py` | assembles the 92-feature matrix, feature descriptions |
| `src/slotwatch/models/lgbm.py` | LightGBM training, TreeSHAP, reason codes |
| `src/slotwatch/models/baseline.py` | hand-written rule baseline |
| `src/slotwatch/evaluation/metrics.py` | PR-AUC, ROC-AUC, FPR/recall at a threshold, block bootstrap |
| `src/slotwatch/decision/policy.py` | tiers and expected cost |
| `src/slotwatch/analysis/policy_analysis.py` | drift, alert-rate matching, cost-optimal budgets |
| `notebooks/01..03` | data exploration, features and graph rings, results and reason codes |
| `src/slotwatch/household/` | **Part A**: simulator, 25 group signals + seller-ring graph, group model, notice-then-pause ladder |
| `scripts/run_family_study.py`, `show_family_results.py`, `make_family_figures.py` | Part A experiment, plain tables, figures |
| `docs/abuse_mechanisms_and_detection.md` | background on subscription/quota abuse and what is and is not implemented |
| `tests/` | 26 unit tests: Part B (no future peeking, no label leakage, TreeSHAP additivity, metrics, tiers, cost, drift) and Part A (deterministic simulator, features ignore ground truth, ring-safe split, evasion effect, ladder) |

---

## 9. How to run it

Requires Python 3.11 or newer. Installation, the tests and the data download were verified on a fresh virtual environment (Python 3.12); training and the dashboard were run in the project's development environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python scripts/download_data.py      # ~700 MB download, builds Parquet (needs network)
pytest                               # 26 tests, a few seconds
python scripts/train_guard.py        # about 6 minutes: ablations + final model + test scoring
python scripts/analyze_policy.py     # drift and cost sensitivity, needs the model above
streamlit run app/dashboard.py       # analyst console
```

Use `python scripts/train_guard.py --skip-ablation` to train and score only (faster).

Outputs are written to `artifacts/ieee_cis_guard/` (model, thresholds, metrics, test scores, feature importance, `policy_analysis.json`).

---

## 10. Limitations and honest caveats

- **One dataset, one period, mostly one run.** Test numbers come from a single scoring of the final model; ablations used 2 seeds. Small differences are not meaningful.
- **Thresholds drifted.** The false-positive budget set on validation was exceeded on test at every level tried.
- **Dollar figures rest on assumed costs.** Challenges are assumed cheap and never to lose a sale; fraud loss is the transaction amount only.
- **Masked signal.** Most of the model's strength comes from columns whose meaning the provider hides, so many explanations cannot be read as a story.
- **Entities are proxies.** There is no real card, account, IP or user ID; the graph and velocity features inherit that.
- **The graph is imperfect.** A component of about 27,800 nodes remains after pruning. The graph is built from all training rows and contains no labels, but a training row's graph features can therefore reflect later training transactions that a live system would not yet have seen (a mild train/serve mismatch).
- **Label delay is an assumption** (7 days). The dataset does not document how its labels were produced or when they arrived.
- **Not production code.** No monitoring, retraining, calibration, fairness review, or human-in-the-loop process is included, and no claim is made about any real service.
- **Part A is simulated.** See [A6](#a6-what-part-a-does-not-show). Part B is real data but is card fraud, not seat resale.
- **Different problem from LLM subscription abuse.** The signals that matter there (IP, ASN, client fingerprints, request logs) are absent from this data; see `docs/`.
