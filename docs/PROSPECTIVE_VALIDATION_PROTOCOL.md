# Prospective Validation Protocol (Task 08A Draft)

> **Status:** Pre-registered offline protocol specification (`08a-prospective-protocol-v1`).  
> **Important:** Zero live collection or prospective evaluation runs have been started. No candidate model has prospective approval or production promotion. All numerical figures below are retrospective development benchmarks (`2022–2026*`) used strictly for sample-size and power planning.

---

## 1. Purpose and Isolation Boundaries

The Task 07D.1 rebuilt research bundle (`07d.1-research-v1`) demonstrated retrospective gains on historical development data. Retrospective tuning and cross-sectional evaluation cannot prove forward generalization under market regime shifts, source feed outages, or changing SME liquidity.

This protocol defines the **pre-registered, immutable statistical plan** governed by [`src/ipo_radar/model/prospective.py`](../src/ipo_radar/model/prospective.py) (`PROTOCOL_VERSION_08A = "08a-prospective-protocol-v1"`) before any genuine live shadow prediction is scored against future listing outcomes.

**Operational guardrails:**
1. Prospective predictions live exclusively in the private research SQLite ledger (`config.RESEARCH_DB`, default `~/.config/ipo-radar/research_ledger.sqlite`).
2. Public inference (`models/bundle.joblib`, `ipo predict`, public dashboard/GUI) remains completely isolated and unchanged.
3. Read-only registration and validation tools never trigger network calls, background daemons, alerts, Optuna tuning, or model retraining.
4. Any post-freeze change to model weights, features, preprocessing, calibration, baselines, or statistical acceptance criteria invalidates the experiment for confirmatory analysis and requires registering a new `experiment_id`.

---

## 2. Pre-Registered Hypotheses

### Primary Hypothesis (`H_PRIM_MAIN_CLOSE`)

| Dimension | Specification |
|---|---|
| **Market segment** | `IN_MAIN` (Indian Mainboard) |
| **Prediction stage** | `close` (Final bidding close cutoff: `18:00 IST` / `12:30 UTC`) |
| **Candidate model** | 5-seed untuned LightGBM (`predict_with_research_bundle`, `F6_live_compatible` features) |
| **Causal comparator** | Dynamic causal `B1` expanding historical same-segment median (`outcome_available_utc < prediction_cutoff_utc`) |
| **Primary endpoint** | Paired MAE difference in listing-open return percentage points (`MAE_ml - MAE_B1 < 0`) |
| **Retrospective ref (07D)** | `15.89 pp` vs `20.41 pp` (`-4.52 pp`, `-22.1%` relative) on `n = 341` development IPOs |

### Secondary Hypotheses (`DEFAULT_SECONDARY_HYPOTHESES`)

| Hypothesis ID | Segment & Stage | Candidate vs Causal Comparator | Primary Endpoint / Scope |
|---|---|---|---|
| `H_SEC_SME_CLOSE` | `IN_SME` / `close` | 5-seed untuned CatBoost + dynamic `B2` fallback vs causal `B2` (rolling-10 median) | Fallback-inclusive MAE & direct-ML MAE; monitor sparse-subscription shift (`2024–2025`) |
| `H_SEC_SME_EARLY` | `IN_SME` / `day1`, `day2` | 5-seed untuned CatBoost + dynamic `B2` fallback vs causal `B2` | MAE and directional accuracy subject to `>= 90%` eligibility coverage |
| `H_SEC_INTERVALS` | `IN_MAIN` (`day1/day2/close`) & `IN_SME` (`pre_open/day1/day2/close`) | `Rolling-50 CQR` anchored on quantile `q50` vs causal historical `[q10, q90]` | Target `75%–85%` empirical coverage (nominal `80%`), mean/median width, and Winkler interval score; evaluated independently of point baseline fallback |
| `H_SEC_PROBABILITY` | `IN_MAIN` / `close` | Uncalibrated `LGBMClassifier` (`AUC >= 0.60`) vs causal historical `positive_listing` prevalence | Brier score, log-loss, ROC-AUC, ECE, calibration slope/intercept (all other cells remain on `historical_prevalence_only`) |

---

## 3. Acceptance Criteria (`DEFAULT_ACCEPTANCE_CRITERIA`)

A prospective candidate cell qualifies for production-promotion consideration **only** if every gate passes cleanly on strictly eligible primary observations:

1. **Eligible sample size floor:** `>= 50` genuinely eligible prospective IPOs (necessary minimum reporting gate — **not** an assumption of full statistical power; see Section 4).
2. **Cluster independence:** `>= 20` independent listing-week clusters.
3. **Coverage floor:** `>= 90.0%` fallback-inclusive prediction coverage measured against the **full eligible IPO universe denominator** (including abstentions, missing schedules, source outages, stale inputs, and missed timing windows — preventing cherry-picking).
4. **Effect size & paired statistical uncertainty:**
   - At least `5.0%` relative MAE improvement over the segment's causal baseline (`<= -0.05 * MAE_baseline`).
   - Upper bound of the paired 95% listing-week block-bootstrap confidence interval for `(MAE_candidate - MAE_baseline)` strictly `< 0.0 pp`.
5. **Prediction intervals (`Rolling-50 CQR`):**
   - Nominal `80%` empirical coverage inside `[75.0%, 85.0%]`.
   - Mean Winkler interval score strictly lower than causal historical empirical quantiles (`[q10, q90]`).
6. **Probability estimates (`IN_MAIN close LGBMClassifier`):**
   - Brier score strictly better than causal historical prevalence, plus `ROC-AUC >= 0.60`.
7. **Integrity & leakage:**
   - Zero unresolved temporal leakage (`post_outcome_backfill`, `post_cutoff_observation`, `impossible_timestamp_ordering`).
   - Zero critical ledger/checksum integrity failures (`verify_integrity()["verified"] == True`).

> **Pre-listing reuse rule:** `pre_listing` forecasts reference the immutable closing forecast (`reused_from_prediction_id`) and are tracked separately (`is_reused_pre_listing = 1`, `counts_toward_universe = 0`). They are **never** double-counted as new independent confirmatory observations alongside `close`.

---

## 4. Development-Based Power & Sample Size Analysis

Because Indian IPOs list in market-regime waves, listing-open return errors correlate within listing weeks. Unclustered normal approximations underestimate sample requirements. Using Task 07D 5-seed strict point-in-time OOF paired error series (`2022–2026*`) in `compute_prospective_power_analysis()` (`alpha = 0.05` two-sided, `power = 0.80`):

| Cohort (`close`) | Dev `n` (Weeks) | Avg IPOs / Week | Baseline MAE | ML MAE | Observed Diff | Obs SD | Week-Mean SD | Power at `n = 50` (Naive) | Req. for 80% Power at Observed Effect (Naive / **Clustered**) | Req. for 80% Power at 5% Rel Floor (Naive / **Weeks**) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`IN_MAIN` (LightGBM vs B1)** | 341 (144) | 2.37 | 20.41 pp | 15.89 pp | `-4.52 pp` | 14.62 pp | 13.44 pp | **`~59.1%`** | 82 IPOs / **70 wks (~166 IPOs)** | 1,611 IPOs / **1,361 wks** |
| **`IN_SME` (CatBoost vs B2)** | 386 (131) | 2.95 | 38.35 pp | 32.84 pp | `-5.52 pp` | 26.32 pp | 17.34 pp | **`~31.7%`** | 179 IPOs / **78 wks (~230 IPOs)** | 1,478 IPOs / **642 wks** |

### Why `n = 50` Is Insufficient for Standalone Confirmatory Claims

- With `n = 50` eligible `IN_MAIN` IPOs at the retrospective `-4.52 pp` effect size, statistical power is only **`~0.591`** (`~59%`), leaving >40% false-negative risk — and even lower (`~32%`) for higher-variance `IN_SME` IPOs.
- Accounting for weekly listing clusters requires **`~70` listing weeks (~166 Mainboard IPOs)** for `IN_MAIN` and **`~78` listing weeks (~230 SME IPOs)** for `IN_SME` to attain 80% power at historical effect sizes (corresponding to roughly ~12–15 months of Mainboard volume at 2024–2025 listing paces of 134–154 Mainboard IPOs/year, and ~10–12 months for SME assuming schedule/subscription feed availability).
- Detecting a minimal `5%` relative improvement (`-1.02 pp` on Mainboard, `-1.92 pp` on SME) would require `>1,400` IPOs and is infeasible in a single annual validation cycle.

---

## 5. Planned Look Boundaries (Alpha-Spending / Peeking Control)

To avoid repeated significance testing ("peeking inflation") during Task 08B+:

- **Fixed checkpoint boundaries:** `planned_sample_reviews = (50, 82, 166)` eligible `IN_MAIN` `close` observations (default `planned_review_date = "2027-06-30"`).
  1. **`n = 50` (Operational & Safety Gate):** Audit coverage denominators (`>= 90%`), latency, missingness patterns, fallback rate, and checksum/temporal integrity **without** claiming final statistical significance or promoting weights.
  2. **`n = 82` (Interim Paired Look):** Report descriptive paired MAE CI and Brier/CQR calibration diagnostics; only exploratory escalation.
  3. **`n = 166` (~70 clustered listing weeks) or `planned_review_date`:** Confirmatory primary hypothesis evaluation for `IN_MAIN` `close`.

---

## 6. Operational Timing Tolerances and IST/UTC Semantics

All timestamps are persisted normalized in **UTC** (ISO-8601) while market sessions use **`Asia/Kolkata` (`IST`, UTC+05:30)** via [`src/ipo_radar/model/cutoffs.py`](../src/ipo_radar/model/cutoffs.py):

- **Closing cutoff:** `18:00 IST` (`12:30 UTC`) on `close_date`.
- **Outcome availability:** `10:00 IST` (`04:30 UTC`) on `listing_date`.
- **Pre-open / Day 1 / Day 2 / Pre-listing:** Strictly resolved from verified issue schedule dates; rows lacking verified `open_date`, `close_date`, or `scheduled_cutoff_utc`, or tagged `"unknown_schedule"` / `"legacy_unknown"`, are excluded from strict primary evaluation.
- **Explicit operational tolerances (`TIMING_TOLERANCES`):**
  - `early_creation_tolerance_seconds`: `1800 s` (30 min before scheduled stage cutoff) -> earlier creation marked `early_before_window`.
  - `late_creation_tolerance_seconds`: `3600 s` (60 min after scheduled stage cutoff, strictly `< outcome_available_utc`) -> later creation marked `late_missed_window` (kept only for diagnostics, never backdated).
  - Exact equality checks:
    - `forecast_created_at_utc >= outcome_available_utc` -> **`post_outcome_backfill`** (rejected from primary evaluation).
    - `observation_available_utc > scheduled_cutoff_utc` -> **`post_cutoff_observation`** (rejected; exact equality `obs == cutoff` permitted).
    - `committed_at_utc < created_at_utc - 5s`, `close_date < open_date`, `listing_date < close_date`, or `outcome_available_utc < scheduled_cutoff_utc` -> **`impossible_timestamp_ordering`**.
