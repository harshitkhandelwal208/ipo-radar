# TASK 09A — Exchange-Native Dataset Reconstruction, Feature Engineering, Build Diagnostics, and Training Readiness

## 1. Objective & Scope

Task 09A establishes a reproducible, fail-closed, point-in-time dataset pipeline under [`src/ipo_radar/data/exchange_native/`](../src/ipo_radar/data/exchange_native/__init__.py) (`schema_version="09a-exchange-native-v1"`, `dataset_version="exchange-native-v1"`, `code_version="task-09a-v1"`) that cleanly separates:

1. **Raw & reconstructed evidence** (`inventory.py`, `reconstruct.py`)
2. **Normalized entity identities & predictions cutoffs** (`identity.py`, `subscriptions.py`, `fundamentals.py`)
3. **Derived strict-allowlist predictors** (`features.parquet`, `feature_registry.json`)
4. **Outcome labels** (`labels.parquet`, preserving verified returns/zeros while isolating quarantined rows)
5. **Audit, eligibility, quarantine, split, coverage, and readiness metadata** (`quality.py`, `leakage.py`, `coverage.py`, `readiness.py`, `materialize.py`, `manifest.py`)

No models were trained, tuned, replaced, or promoted. All protected research and production artifacts remain bit-for-bit unmodified.

---

## 2. Workstream Architecture & Documentation Index

| Workstream | Core Modules | Generated Documentation |
| :--- | :--- | :--- |
| **09A.1 Historical Reconstruction** | [`inventory.py`](../src/ipo_radar/data/exchange_native/inventory.py), [`reconstruct.py`](../src/ipo_radar/data/exchange_native/reconstruct.py) | [`HISTORICAL_DATA_INVENTORY.md`](HISTORICAL_DATA_INVENTORY.md), [`HISTORICAL_RECONSTRUCTION_REPORT.md`](HISTORICAL_RECONSTRUCTION_REPORT.md) |
| **09A.2 Identity Reconciliation** | [`identity.py`](../src/ipo_radar/data/exchange_native/identity.py) | [`IPO_IDENTITY_RESOLUTION.md`](IPO_IDENTITY_RESOLUTION.md), [`IDENTITY_RECONCILIATION_REPORT.md`](IDENTITY_RECONCILIATION_REPORT.md) |
| **09A.3 Subscription Features** | [`subscriptions.py`](../src/ipo_radar/data/exchange_native/subscriptions.py) | [`EXCHANGE_SUBSCRIPTION_FEATURES.md`](EXCHANGE_SUBSCRIPTION_FEATURES.md), [`SUBSCRIPTION_FEATURE_COVERAGE.md`](SUBSCRIPTION_FEATURE_COVERAGE.md) |
| **09A.4 Prospectus & Fundamentals** | [`fundamentals.py`](../src/ipo_radar/data/exchange_native/fundamentals.py) | [`PROSPECTUS_FEATURES.md`](PROSPECTUS_FEATURES.md), [`FUNDAMENTAL_FEATURE_COVERAGE.md`](FUNDAMENTAL_FEATURE_COVERAGE.md) |
| **09A.5 Data Quality & Leakage Audit** | [`quality.py`](../src/ipo_radar/data/exchange_native/quality.py), [`leakage.py`](../src/ipo_radar/data/exchange_native/leakage.py) | [`EXCHANGE_DATA_QUALITY_REPORT.md`](EXCHANGE_DATA_QUALITY_REPORT.md), [`EXCHANGE_LEAKAGE_AUDIT.md`](EXCHANGE_LEAKAGE_AUDIT.md) |
| **09A.6 Coverage & Training Readiness** | [`coverage.py`](../src/ipo_radar/data/exchange_native/coverage.py), [`readiness.py`](../src/ipo_radar/data/exchange_native/readiness.py) | [`TRAINING_READINESS_REPORT.md`](TRAINING_READINESS_REPORT.md), [`EXCHANGE_DATASET_COVERAGE.md`](EXCHANGE_DATASET_COVERAGE.md), [`CHRONOLOGICAL_SPLIT_PLAN.md`](CHRONOLOGICAL_SPLIT_PLAN.md), [`DATA_ACQUISITION_PRIORITIES.md`](DATA_ACQUISITION_PRIORITIES.md) |
| **09A.7 Integration & CLI** | [`contracts.py`](../src/ipo_radar/data/exchange_native/contracts.py), [`materialize.py`](../src/ipo_radar/data/exchange_native/materialize.py), [`manifest.py`](../src/ipo_radar/data/exchange_native/manifest.py), [`dataset.py`](../src/ipo_radar/cli/commands/dataset.py) | [`docs/TASK_09A.md`](TASK_09A.md), [`docs/handoffs/TASK_09A.md`](handoffs/TASK_09A.md) |

---

## 3. Private Storage Layout & CLI Interfaces

Materialized candidate datasets live strictly outside Git inside the private configuration root (`$IPO_RADAR_CONFIG/experiments/task09a/runs/<dataset-version>-<variant>-<hash12>/`), defaulting to `~/.config/ipo-radar/experiments/task09a/`. Each atomic run directory contains 13 verified files:
- Tabular Parquet layers: `dataset.parquet`, `features.parquet`, `labels.parquet`, `eligibility.parquet`, `quarantine.parquet`
- Deterministic metadata & audit reports: `feature_registry.json`, `provenance.json`, `split_manifest.json`, `coverage.json`, `quality_report.json`, `leakage_report.json`, `training_readiness.json`
- Signed checksum manifest: `dataset_manifest.json`

Read-only inspection commands (all `network_calls=0`, `mutated=false`, `promotion_decision="none"`):
```bash
.venv/bin/ipo research dataset inventory --json
.venv/bin/ipo research dataset reconstruct --json
.venv/bin/ipo research dataset identity --json
.venv/bin/ipo research dataset features --variant A_STRUCTURAL_BASELINE --json
.venv/bin/ipo research dataset quality --variant A_STRUCTURAL_BASELINE --json
.venv/bin/ipo research dataset leakage --variant A_STRUCTURAL_BASELINE --json
.venv/bin/ipo research dataset coverage --json
.venv/bin/ipo research dataset readiness --json
.venv/bin/ipo research dataset verify --json
.venv/bin/ipo research dataset manifest --json
```

Candidate dataset build command (`stage` progress written exclusively to `stderr`, pure JSON on `stdout`):
```bash
.venv/bin/ipo research dataset build --variant A_STRUCTURAL_BASELINE --json
```

---

## 4. Build Performance & Temporal Integrity Diagnostic Fixes

During the initial Task 09A build run on full India archives (`2,787` India rows out of `4,933` global rows across `46,219` rows in `indices.parquet`), four concrete performance and correctness defects were identified and fixed:

1. **`point_in_time_context` O(N × M) Market History Scan (`>65 min` bottleneck -> `42.34 s` full build):**
   - **Root cause:** Calling `point_in_time_context()` inside per-IPO feature construction and again inside `evaluate_all_variants()` / `extract_variant_split_records()` re-scanned all `46,219` rows of `indices.parquet` via Python row loops (~`0.32 s` bare, ~`0.8–1.0 s` under `tracemalloc`) thousands of times.
   - **Fix:** Added [`PreparedIndexContext`](../src/ipo_radar/data/context.py#L650) and [`prepare_point_in_time_index_cache`](../src/ipo_radar/data/context.py#L662) using pre-sorted `datetime64[ns]` + `int64` epoch-microsecond arrays and `np.searchsorted` lookups (including cutoff-scoped `hol_avail_us_sorted` and `invalid_close_avail_us_sorted` counters), plus shared `prepared_indices` reuse across `materialize.py` and `coverage.py`. Per-query latency dropped ~`400x` (`0.3227 s` -> `0.78–0.86 ms`) with verified bit-for-bit feature, `context_as_of`, `filter_stats`, and `context_notes` equivalence.
2. **Quadratic `identity.reconcile_identities` Clustering (`7.11 s` -> `0.41 s`):**
   - **Root cause:** Nested O(N²) pairwise loops in duplicate detection and issuer-cluster merging.
   - **Fix:** Replaced with deterministic inverted-index bucket candidate generation (`isin`, `cin`, `nse_id`, `bse_id`, `bse_code`, `nse_sym`, `legal`, `ckey`, `core`, `open`, `list`, prefixes, alias keys), yielding identical cluster assignments (`2,742` identities, content hash unchanged) ~`17x` faster.
3. **Provenance Preservation & Leakage Suppression Prevention (`materialize.py` & `leakage.py`):**
   - **Root cause:** Previous lines 609–615 of `materialize.py` cleared `first_available_utc` for non-`market_indices` features on Variants A/B, erasing distinction between genuinely late observations and undated archival snapshots, while `_historical_to_identity_input()` passed archival Parquet build timestamps (`2026-12-12T07:34:08+00:00`) as identity `available_at_utc` decision times on historical IPOs.
   - **Fix:** Removed post-hoc provenance clearing. Genuine observations, filings, and `market_indices` retain exact `first_available_utc` on ALL variants so `audit_leakage` fails closed (`feature_available_after_cutoff`) whenever a late observation touches Variant A or B. Archival rows keep `local_materialization_utc` explicitly in `raw_evidence`/`diagnostics`/`formula`, set `first_available_utc=None` only for unverified archival metadata, fail `require_verified_timestamps=True` with `unknown_historical_availability_not_verified_pre_cutoff`, and report `temporal_causality_with_unverified_archival_metadata` (distinct from `verified_precutoff_temporal_causality`).
4. **Calendar Year Scoping, Trailing-Space Identity Matching, Cluster Merging, and Variant Quality Scoping:**
   - Scoped `_trailing_window_has_gap()` in `context.py` to enforce exact official exchange holidays only on calendar years covered by `holidays`/`special_trading_days` (`2026` currently loaded), avoiding false missing-session rejections across `2009–2025` holidays while keeping `2026` strict.
   - Normalized stripped `record_ids` lookups and merged member structural fields/clean outcomes per `CanonicalIPOIdentity` cluster in `materialize.py`, recovering `6` trailing-whitespace records (`2,736 -> 2,742` dataset rows) and aligning Variant A eligible counts 1:1 with `coverage.py` (`1,147` unique IPOs).
   - Scoped `quality_results={norm_variant: quality_res}` in `assess_all_variants()` and refined `quality.py` so `allow_archival_baseline=True` (for baseline/benchmark Variants A & B only) warns rather than hard-blocks historical baseline archival timestamps, while keeping exchange-native Variants C–G fail-closed.

---

## 5. Measured Subset & Full Build Benchmarks

| Scale | `eligible_unique_ipos` | `leakage_status` | `total_s` | `index_prepare_s` | `identity_s` | `features_s` | `audit_s` | `readiness_s` | Peak Mem (`MB`) |
|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| `100` rows | `42` | `PASS` | `6.10` | `4.43` | `0.23` | `0.22` | `0.34` | `0.21` | `18.96` |
| `500` rows | `132` | `PASS` | `8.69` | `4.10` | `1.09` | `0.98` | `0.99` | `0.81` | `19.64` |
| `1,000` rows | `308` | `PASS` | `13.49` | `4.08` | `2.42` | `2.25` | `2.08` | `1.66` | `21.01` |
| **Full (`2,787` India rows -> `2,742` unique IPOs)** | **`1,147`** | **`PASS`** | **`42.34`** | `4.33` | `6.48` | `10.69` | `7.32` | `9.87` | **`45.15`** |

---

## 6. Genuine Materialized Coverage & Readiness (`exchange-native-v1`)

| Variant | Readiness State | Eligible Unique IPOs (`IN_MAIN` / `IN_SME`) | Outcomes (`+` / `-` / `0` / missing) | Chronological Splits | Status / Blockers |
| :--- | :--- | ---: | :--- |---:|:---|
| **`A_STRUCTURAL_BASELINE`** | **`READY_FOR_BASELINE_RESEARCH`** | **1,147** (`527` / `620`) | `946` / `201` / `0` / `68` | `24` | Ready for pre-issue baseline research (archival baseline caveat logged in `warning_checks`) |
| **`B_EXISTING_CONSOLIDATED_BENCHMARK`** | **`READY_FOR_EXPERIMENTAL_BENCHMARKING`** | **2,148** (`593` / `1,555`) | `1,711` / `437` / `0` / `356` | *(ref: `29`)* | Historical reference benchmark only (`REFERENCE_ONLY_NOT_EXCHANGE_NATIVE`, `STATIC_POST_HOC_ARCHIVE`, `RAW_INPUTS_UNAVAILABLE`) |
| **`C_NSE_NATIVE`** | `UNAVAILABLE` | **0** (`0` / `0`) | `0` / `0` / `0` / `0` | `0` | `NO_VERIFIED_VARIANT_SOURCE_EVIDENCE`, `ELIGIBLE_COUNT:0` |
| **`D_BSE_NATIVE`** | `UNAVAILABLE` | **0** (`0` / `0`) | `0` / `0` / `0` / `0` | `0` | `NO_VERIFIED_VARIANT_SOURCE_EVIDENCE`, `ELIGIBLE_COUNT:0` |
| **`E_VERIFIED_CONSOLIDATED_EXCHANGE`** | `INSUFFICIENT_SOURCE_EVIDENCE` | **0** (`0` / `0`) | `0` / `0` / `0` / `0` | `0` | `SEMANTICS_NOT_ESTABLISHED`, `NO_VERIFIED_ELIGIBLE_EVENTS` |
| **`F_SUBSCRIPTION_TRAJECTORY`** | `UNAVAILABLE` | **0** (`0` / `0`) | `0` / `0` / `0` / `0` | `0` | `NO_VERIFIED_VARIANT_SOURCE_EVIDENCE`, `ELIGIBLE_COUNT:0` |
| **`G_FUNDAMENTAL_MARKET_CONTEXT`** | `UNAVAILABLE` | **0** (`0` / `0`) | `0` / `0` / `0` / `0` | `0` | `NO_VERIFIED_VARIANT_SOURCE_EVIDENCE`, `ELIGIBLE_COUNT:0` |

---

## 7. Operational Rollback & Clean Removal

All materialized Task 09A artifacts reside strictly inside `$IPO_RADAR_CONFIG/experiments/task09a/` with `0o700` directory and `0o600` file permissions and zero coupling to the protected production bundle (`models/bundle.joblib`), audited training Parquet (`data/processed/ipos.audited-v2.parquet`), or frozen research bundle (`$IPO_RADAR_CONFIG/experiments/task07d/research_bundle/`). To roll back a materialized run directory cleanly:

```bash
rm -rf "${IPO_RADAR_CONFIG:-$HOME/.config/ipo-radar}/experiments/task09a/runs/exchange-native-v1-a_structural_baseline-e3fd1f7b1594"
```
