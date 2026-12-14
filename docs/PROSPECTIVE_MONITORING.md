# Prospective Model Performance Monitoring (`PROSPECTIVE_MONITORING.md`)

> **Status:** Read-only offline monitoring layer (`08d-prospective-monitoring-v1`).  
> **Live Prospective Cohort:** Empty / not yet started (`research_ledger.sqlite` does not exist; zero genuine prospective forecasts or outcomes exist). Monitoring reports run before real prospective records arrive report `cohort_empty: true` and `insufficient_for_evaluation: true`.

---

## 1. Purpose and Isolation Boundaries

Task 08D provides a **private, strictly read-only** monitoring and aggregate reporting layer over:
- The Prospective Experiment Registry (`prospective_experiments`)
- The Immutable Shadow Forecast Ledger (`prospective_forecast_ledger`, `forecast_eligibility_ledger`, `baseline_provenance_log`)
- The Immutable Listing Outcome Ledger (`outcome_ipo_registry`, `outcome_state_events`, `listing_outcome_events`, `prediction_outcome_links`, `listing_outcome_quarantine`, `outcome_quarantine_resolutions`)

Implementation spans pure statistical/metric computation in [`src/ipo_radar/model/prospective_metrics.py`](../src/ipo_radar/model/prospective_metrics.py), read-only SQLite snapshot joining and report generation in [`src/ipo_radar/live/monitoring.py`](../src/ipo_radar/live/monitoring.py), and private CLI commands in [`src/ipo_radar/cli/commands/monitor.py`](../src/ipo_radar/cli/commands/monitor.py).

**Hard operational boundaries:**
1. **Zero network calls:** Monitoring never opens sockets or contacts external providers.
2. **Zero SQLite writes:** Opens existing databases via read-only snapshot connections (`PRAGMA query_only=ON`, `?mode=ro` / `?mode=ro&immutable=1`) and never creates `research_ledger.sqlite` when absent.
3. **No experiment activation or promotion:** Never transitions experiment lifecycle state and never promotes model weights (`governance.promotion_decision = "none"`).
4. **No duplicate storage:** Joins immutable forecasts to verified outcomes strictly through existing `prediction_outcome_links`.

---

## 2. Private Research CLI Commands

All commands live under `ipo research monitor` and accept `--db PATH` or `--config-dir PATH` (defaulting to `config.RESEARCH_DB`, i.e., `~/.config/ipo-radar/research_ledger.sqlite`).

| Command | Purpose |
|---|---|
| `ipo research monitor status [--experiment-id ID] [--segment SEG] [--stage STG] [--listing-from YYYY-MM-DD] [--listing-to YYYY-MM-DD] [--revision-mode latest\|as_originally_observed] [--as-of-utc ISO8601] [--db PATH] [--config-dir PATH] [--json] [--plain]` | Compact read-only monitoring status and denominator summary |
| `ipo research monitor report [--experiment-id ID] [--segment SEG] [--stage STG] [--listing-from YYYY-MM-DD] [--listing-to YYYY-MM-DD] [--revision-mode latest\|as_originally_observed] [--as-of-utc ISO8601] [--ipos-path PATH] [--out PATH] [--db PATH] [--config-dir PATH] [--json] [--plain]` | Full aggregate-only report (denominators, point/interval/probability metrics, uncertainty intervals, reuse audit, protocol checkpoint progress) |
| `ipo research monitor verify [--experiment-id ID] [--db PATH] [--config-dir PATH] [--json] [--plain]` | Verify SQLite structural integrity, forecast/outcome/link SHA-256 checksums, column-payload parity, eligibility parity, and `pre_listing` reuse parity |
| `ipo research monitor review [--experiment-id ID] [--segment SEG] [--stage STG] [--listing-from YYYY-MM-DD] [--listing-to YYYY-MM-DD] [--revision-mode latest\|as_originally_observed] [--as-of-utc ISO8601] [--ipos-path PATH] [--out PATH] [--strict] [--db PATH] [--config-dir PATH] [--json] [--plain]` | Deterministic read-only checkpoint governance review over `build_monitoring_report()` (see [`TASK_08E.md`](TASK_08E.md)) |
| `ipo research monitor disposition list [--experiment-id ID] [--as-of-utc ISO8601] [--db PATH] [--config-dir PATH] [--json] [--plain]` | Read-only listing of immutable governance dispositions |
| `ipo research monitor disposition record --experiment-id ID --disposition DISP --reviewer WHO [--reason TEXT] [--notes TEXT] [--as-of-utc ISO8601] [--idempotency-key KEY] [--dry-run] [--db PATH] [--config-dir PATH] [--json] [--plain]` | Record an immutable governance disposition on an initialized ledger without promoting models or activating experiments |

**Safe file export (`--out`):** Writing `--out` uses `O_CREAT | O_EXCL` with POSIX `0o600` permissions, refuses to overwrite an existing file, and refuses to target the research database itself.

**Exit codes:**
- `monitor status` and `monitor report` exit `0` cleanly on empty/missing databases or valid reads, and exit `1` (`EXIT_ERROR`) on corrupt databases, invalid arguments, or `--out` guard violations.
- `monitor verify` exits `1` (`EXIT_ERROR`) if the database is missing or any integrity/checksum check fails.
- `monitor review` and `monitor disposition list|record` exit `0` on valid reads/writes, `2` (`EXIT_NOT_AVAILABLE`) when storage is missing or uninitialized (or `--strict` review is not `reviewable`), and `1` (`EXIT_ERROR`) on corrupt databases, invalid dispositions/reasons, unknown experiments, or idempotency conflicts.

---

## 3. Denominator Preservation & Outcome Partition

Coverage and performance never omit IPOs with missing forecasts, abstentions, missed windows, pending outcomes, or quarantined outcomes. For every non-reused candidate window `(experiment_id, canonical_ipo_id, market_segment, requested_stage)` with `counts_toward_universe = 1`:

| Field | Definition |
|---|---|
| `eligible_windows` | Full experiment universe denominator for the filtered cell/cohort (excludes `pre_listing` reused echoes) |
| `committed_forecast_rows` | Non-reused windows with a row in `prospective_forecast_ledger` |
| `without_committed_forecast` | Non-reused eligibility windows where `prediction_id` is `NULL` |
| `direct_model_forecasts` | Windows with `eligibility_status == "forecast_generated"` |
| `baseline_fallbacks` | Windows with `eligibility_status == "historical_baseline_fallback"` (`B1`/`B2`) |
| `generated_forecasts` | `direct_model_forecasts + baseline_fallbacks` |
| `missed_windows` | Windows with `eligibility_status == "missed_prediction_window"` (unrecorded or late-committed past tolerance) |
| `abstentions` | Non-reused non-primary windows excluding `missed_prediction_window` (`model_abstained`, `missing_schedule`, `missing_subscription_data`, `source_outage`, `stale_input`, `incompatible_bundle`, `invalid_data`, `unsupported_segment`, `ineligible_historical_observation`) |
| `abstentions_including_missed` | `abstentions + missed_windows` |
| `completed_evaluation_pairs` | Linked forecast–outcome pairs passing all checksum, temporal (`max(predicted_at, committed_at) < outcome_available_utc`), forecast eligibility, link (`LINKED_PRIMARY`, `counts_toward_paired_eval = 1`), and outcome eligibility checks |
| `linked_ineligible_pairs` | Linked pairs excluded from primary scoring (e.g., `LINKED_ABSTENTION_OR_MISSED`, `INELIGIBLE_OUTCOME_BEFORE_PREDICTION`, `EXCLUDED_UNKNOWN_OUTCOME_PROVENANCE`, `EXCLUDED_EXPERIMENT_INCOMPATIBLE`) |
| `verified_outcomes_unlinked` | Windows lacking a forecast link where a verified `ListingOutcomeEvent` exists for the IPO |
| `quarantined_outcomes` | Windows without a verified outcome that have an unresolved entry in `listing_outcome_quarantine` as of `as_of_utc` |
| `unavailable_or_cancelled_outcomes` | Windows without a verified outcome in terminal non-listing state (`OUTCOME_UNAVAILABLE`, `LISTING_CANCELLED`, `LISTING_SUSPENDED`) |
| `pending_outcomes` | Remaining eligible windows awaiting a verified outcome |

Every non-reused window partitions cleanly into one of: `completed_evaluation_pairs`, `linked_ineligible_pairs`, `verified_outcomes_unlinked`, `quarantined_outcomes`, `unavailable_or_cancelled_outcomes`, or `pending_outcomes`.

### Reused `pre_listing` Isolation

`pre_listing` predictions reuse the immutable `close` forecast (`is_reused_estimate = 1`, `counts_toward_universe = 0`). Monitoring:
- Never includes `pre_listing` rows in `eligible_windows` or `completed_evaluation_pairs`.
- Never pools `pre_listing` with `close` or other stages in sample counts or metrics.
- Tracks `reused_pre_listing_records`, `reused_pre_listing_linked`, `reused_pre_listing_missed_close`, `reused_parity_verified`, and `reused_parity_mismatches` separately with `independent_eval_allowed: false` and `independent_observations_count: 0`.

---

## 4. Metric Definitions

All metrics are computed on `open_gain_pct = 100 * (px_open / issue_price - 1)` from verified outcomes (`VALID_OUTCOME_LABEL_STATUSES`) and immutable forecast records.

### Point Predictions (`fallback_inclusive` and `direct_ml_only`)

Evaluated both on all eligible primary pairs (`forecast_generated` + `historical_baseline_fallback`) and on `direct_ml_only` (`forecast_generated` only):
- **MAE:** $\frac{1}{n}\sum |p_i - y_i|$
- **Median Absolute Error (`medae`):** $\operatorname{median}(|p_i - y_i|)$
- **RMSE:** $\sqrt{\frac{1}{n}\sum (p_i - y_i)^2}$
- **Signed Bias (`signed_bias`):** $\frac{1}{n}\sum (p_i - y_i)$ (positive indicates over-prediction)
- **Directional Accuracy (`directional_accuracy_pct`):** $100 \times \frac{1}{n}\sum \mathbb{1}[\text{strict sign match}(p_i, y_i)]$ (`p == 0` matches only `y == 0`), reported with a 95% Wilson score interval; also reports **Balanced Directional Accuracy** (`balanced_directional_accuracy_pct`) when both positive and non-positive listings exist.
- **Paired Differences vs Preregistered Baseline (`B1`/`B2`):**
  - `paired_mae_diff`: $\frac{1}{n}\sum (|p_i - y_i| - |b_i - y_i|)$ (negative favors forecast)
  - `paired_rel_mae_improvement_pct`: $100 \times (\text{MAE}_{\text{base}} - \text{MAE}_{\text{cand}}) / \text{MAE}_{\text{base}}$
  - **Uncertainty intervals:** 95% listing-week block-bootstrap CIs (`n_boot = 2000`, `seed = 11`, clustered by ISO `(year, week)` of `listing_date`) and one-sided bootstrap p-value (`bootstrap_diff_and_p`).

### Prediction Intervals (Evaluated Independently)

Intervals (`[interval_p10, interval_p90]`, nominal 80% target band `[75%, 85%]`) are evaluated independently of whether the point forecast used ML or a dynamic `B1`/`B2` fallback:
- **Empirical Coverage (`coverage_pct`):** $100 \times \frac{1}{n}\sum \mathbb{1}[l_i \le y_i \le u_i]$ with 95% Wilson CI (`coverage_wilson_95_ci`).
- **Mean & Median Width:** mean and median of $\max(0, u_i - l_i)$.
- **Winkler Interval Score (`mean_interval_score`, `median_interval_score`):**
  $$S_\alpha(l, u; y) = (u - l) + \frac{2}{\alpha}(l - y)_+ + \frac{2}{\alpha}(y - u)_+, \quad \alpha = 0.20$$
- **Comparator:** When causal baseline history matching `baseline_history_hash` is available (from `config.IPOS_PARQUET` merged with verified outcomes strictly prior to `scheduled_cutoff_utc`), compares against causal historical `[q10, q90]` via `paired_interval_score_diff` and listing-week block-bootstrap CI.

### Positive-Listing Probabilities (Evaluated Independently)

Evaluated against `positive_listing = (open_gain_pct > 0.0)`:
- **Brier Score (`brier_score`):** $\frac{1}{n}\sum (\hat{p}_i - y_{b,i})^2$
- **Log Loss (`log_loss`):** binary cross-entropy with probabilities clipped to $[10^{-15}, 1 - 10^{-15}]$
- **ROC-AUC (`roc_auc`):** computed when both positive and non-positive classes exist in the cohort
- **Calibration Summaries:**
  - `ece_10bin` and 10 equal-width `reliability_bins` (`0-10%` through `90-100%`)
  - Logistic recalibration `calibration_slope` and `calibration_intercept` (`logit(y) ~ a + b * logit(p)`)
- **Comparator:** Compares against hash-verified causal historical positive-listing prevalence (`paired_brier_diff`, `paired_log_loss_diff`, and block-bootstrap CIs) when matching baseline history is present; cells configured with `prob_source = "historical_prevalence_only"` are clearly identified.

---

## 5. Minimum-Sample Rules

Rather than emitting unstable statistics on tiny cohorts, monitoring enforces explicit tiered thresholds:

| Threshold | Constant | Rule |
|---|---|---|
| `n == 0` | — | `status = "empty"`; all metrics `null` |
| `0 < n < 15` | `MIN_DESCRIPTIVE_SAMPLE = 15` | `status = "insufficient_evidence"`; unstable point, interval, and probability metrics suppressed (`null`) with explicit `insufficient_reasons` |
| `15 <= n < 30` or `n_weeks < 10` | `MIN_CAL_SLOPE_SAMPLE = 20` | `status = "preliminary_descriptive"`; descriptive metrics + Wilson 95% CIs reported; logistic calibration slope/intercept requires `n >= 20` and non-degenerate classes; block-bootstrap CIs suppressed (`null`) |
| `n >= 30` and `n_weeks >= 10` | `MIN_CI_ROWS = 30`, `MIN_CI_WEEKS = 10` | `status = "ci_available"`; full listing-week block-bootstrap 95% CIs computed |
| `n >= 50` and `n_weeks >= 20` | `MIN_PROTOCOL_SAMPLE = 50`, `MIN_PROTOCOL_WEEKS = 20` | `sample_maturity = "operational_look_reached"` (confirmatory horizon `n >= 166` for `IN_MAIN close` per [`PROSPECTIVE_VALIDATION_PROTOCOL.md`](PROSPECTIVE_VALIDATION_PROTOCOL.md)); `promotion_decision` remains `"none"` |

---

## 6. Reproducible `as_of_utc` & Outcome Revision Modes

Every report records `filters.as_of_utc`, `filters.as_of_mode` (`"point_in_time"` vs `"unbounded_current"`), and `filters.outcome_revision_mode`:
- **`as_of_utc` filtering:** A report at UTC instant $T$ includes only forecasts with `committed_at_utc <= T`, eligibility events with `recorded_at_utc <= T`, outcome events with `committed_at_utc <= T`, links with `linked_at_utc <= T`, registry entries with `registered_at_utc <= T`, state events with `recorded_at_utc <= T`, quarantines with `quarantined_at_utc <= T`, and quarantine resolutions with `reviewed_at_utc <= T`. Re-running a report for past instant $T$ after later outcomes or revisions arrive reproduces the exact same cohort counts and metrics.
- **`latest` revision mode:** For each prediction/IPO visible as of $T$, selects the highest `linked_revision_seq` visible as of $T$. A revision updates the outcome value without multiplying the sample size.
- **`as_originally_observed` revision mode:** Selects `linked_revision_seq == 1` visible as of $T$ to reproduce scoring against initial verified outcomes.

---

## 7. Privacy, Integrity & Known Limitations

- **Aggregate-only outputs:** All monitoring reports pass through `redact_mapping` and `sanitize_json_numbers`. Private IPO identifiers (`canonical_ipo_id`, `ipo_id`, `company_name`, `symbol`, `isin`), `prediction_id`s, `outcome_id`s, alert credentials, and home paths are never emitted in `status` or `report` outputs.
- **Tamper detection:** Checksum verification runs before scoring. If any forecast, outcome, link, eligibility, experiment, or `pre_listing` reuse parity check fails, `integrity_verified` is `false`, metrics are withheld, and the CLI exits with status `1`.
- **Known limitations:**
  1. **Local SQLite trust boundary:** As documented in [`FORECAST_LEDGER.md`](FORECAST_LEDGER.md), local SHA-256 checksums detect accidental corruption and inconsistent edits, not a privileged local operator rewriting the SQLite database and recomputing matching hashes without an external append-only witness.
  2. **Causal comparator reconstruction:** `ProspectiveForecastRecord` stores scalar `baseline_pred` and `baseline_history_hash` rather than `baseline_q10`, `baseline_q90`, and `baseline_pos_rate`. Point baseline comparisons are always self-contained; interval and probability comparator differentials require matching `baseline_history_hash` against `ipos_path` + visible outcomes (`hash_verified_causal_history`) and otherwise report `unavailable_without_baseline_history` cleanly without guessing.
  3. **No live prospective cohort yet:** Zero live collection or outcome reconciliation runs have occurred (`genuine_prospective_records_present: false`).

---

## 8. Reproducible Synthetic Examples

Run the isolated Task 08C synthetic lifecycle into a temporary SQLite file and inspect it with Task 08D monitoring (zero impact on `~/.config/ipo-radar/`):

```bash
# 1. Inspect current (empty) local monitoring state safely
env -u TERM .venv/bin/ipo research monitor status --json
env -u TERM .venv/bin/ipo research monitor report --json

# 2. Run the full synthetic monitoring test suite (covers empty cohorts, denominators,
#    revisions, as_of cutoffs, B2 fallbacks, reused pre_listing, min-sample rules, & tampering)
env -u TERM .venv/bin/python -m pytest -v tests/test_task08d.py

# 3. Reproducible point-in-time report query on an isolated synthetic DB
env -u TERM .venv/bin/ipo research monitor report \
  --db /tmp/isolated_synth_ledger.sqlite \
  --experiment-id EXP_SYNTH_01 \
  --as-of-utc 2026-11-09T06:00:00Z \
  --revision-mode as_originally_observed \
  --json

# 4. Read-only checkpoint governance review & disposition preview (Task 08E)
env -u TERM .venv/bin/ipo research monitor review \
  --db /tmp/isolated_synth_ledger.sqlite \
  --experiment-id EXP_SYNTH_01 \
  --json
env -u TERM .venv/bin/ipo research monitor disposition record \
  --db /tmp/isolated_synth_ledger.sqlite \
  --experiment-id EXP_SYNTH_01 \
  --disposition blocked_pending_evidence \
  --reviewer ops_reviewer \
  --reason "Synthetic example awaiting 50-IPO sample floor" \
  --dry-run \
  --json
```
