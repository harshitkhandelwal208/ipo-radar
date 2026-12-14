# Handoff — TASK 09A: Exchange-Native Dataset Reconstruction, Feature Engineering, Build Diagnostics & Training Readiness

- **Status Verdict:** `ENGINEERING COMPLETE — PARTIAL DATASET READINESS` (`A_STRUCTURAL_BASELINE`: `READY_FOR_BASELINE_RESEARCH`; `B_EXISTING_CONSOLIDATED_BENCHMARK`: `READY_FOR_EXPERIMENTAL_BENCHMARKING` reference only; `C`–`G`: `UNAVAILABLE` / `INSUFFICIENT_SOURCE_EVIDENCE`)
- **Dataset / Schema Version:** `dataset_version="exchange-native-v1"`, `schema_version="09a-exchange-native-v1"`, `code_version="task-09a-v1"`
- **Network Calls During Build & Verification:** `0` (`mutated=true` only under private `~/.config/ipo-radar/experiments/task09a/runs/`)
- **Protected Artifacts Modified:** `false` (`0` changes)

---

## 1. Historical Population Reconciliation (`4,933` -> `2,787` -> `2,742` -> `1,147` / `2,148`)

1. **`4,933` global historical rows** in [`data/processed/ipos.audited-v2.parquet`](../../data/processed/ipos.audited-v2.parquet) (`3,569` global clean `list_open_gain_pct` labels).
2. **`2,787` India rows** after separating non-India jurisdictions (`1,029` `IN_MAIN`, `1,758` `IN_SME`; `2,193` clean row-level India open labels: `608` `IN_MAIN`, `1,585` `IN_SME`; `0` verified flat zeros; `211` quarantined open-label candidates: `121` `unresolved`, `90` `placeholder_zero`).
3. **`2,742` unique reconciled historical India IPO clusters** (`2,736` issuers, `2,738` securities) after deterministic cross-exchange/alias reconciliation collapsed `45` duplicate rows (with `1` conflicting-date identity `Mrs. Bectors Food Specialities` and `29` unverified fuzzy-name `ambiguous` clusters quarantined from eligibility). Adding `21` legacy `ipo_id` keys from `state.sqlite` (`968` `legacy_unknown` snapshot rows) yields `2,763` unique evaluated IDs in `coverage.json`.
4. **`1,147` strict pre-issue `A_STRUCTURAL_BASELINE` eligible unique IPOs** (`527` `IN_MAIN`, `620` `IN_SME`; `946` positive, `201` negative, `0` verified flat, `68` source-ready missing outcomes; `24` chronological walk-forward folds at `min_train_events=30`, `17` folds at `min_train_events=100`).
5. **`2,148` `B_EXISTING_CONSOLIDATED_BENCHMARK` eligible unique IPOs** (`593` `IN_MAIN`, `1,555` `IN_SME`; `1,711` positive, `437` negative) — retained **strictly as an experimental reference** (`raw_inputs_available=False`, static post-hoc summaries).
6. **`0` eligible unique IPOs for exchange-native `C`–`G`** because local `observation_store.sqlite` and `filing_import.sqlite` have `0` records and all `state.sqlite` rows (`968`) carry `legacy_unknown` provenance.

---

## 2. Candidate Variant Readiness Matrix

| Variant | Readiness State | Eligible Unique IPOs (`IN_MAIN` / `IN_SME`) | Outcomes (`+` / `-` / `0` / missing) | Blockers / Caveats |
| :--- | :--- | ---: | :--- | :--- |
| `A_STRUCTURAL_BASELINE` | `READY_FOR_BASELINE_RESEARCH` | **1,147** (`527` / `620`) | `946` / `201` / `0` / `68` | Warnings only: `archival_baseline_unverified_timestamps`, `ineligible_row_price_or_ohlc_anomaly` (`0` failed checks) |
| `B_EXISTING_CONSOLIDATED_BENCHMARK` | `READY_FOR_EXPERIMENTAL_BENCHMARKING` | **2,148** (`593` / `1,555`) | `1,711` / `437` / `0` / `356` | `REFERENCE_ONLY_NOT_EXCHANGE_NATIVE`, `STATIC_POST_HOC_ARCHIVE`, `RAW_INPUTS_UNAVAILABLE` |
| `C_NSE_NATIVE` | `UNAVAILABLE` | **0** (`0` / `0`) | `0` / `0` / `0` / `0` | `NO_VERIFIED_VARIANT_SOURCE_EVIDENCE`, `ELIGIBLE_COUNT:0` |
| `D_BSE_NATIVE` | `UNAVAILABLE` | **0** (`0` / `0`) | `0` / `0` / `0` / `0` | `NO_VERIFIED_VARIANT_SOURCE_EVIDENCE`, `ELIGIBLE_COUNT:0` |
| `E_VERIFIED_CONSOLIDATED_EXCHANGE` | `INSUFFICIENT_SOURCE_EVIDENCE` | **0** (`0` / `0`) | `0` / `0` / `0` / `0` | `SEMANTICS_NOT_ESTABLISHED`, `NO_VERIFIED_ELIGIBLE_EVENTS` |
| `F_SUBSCRIPTION_TRAJECTORY` | `UNAVAILABLE` | **0** (`0` / `0`) | `0` / `0` / `0` / `0` | `NO_VERIFIED_VARIANT_SOURCE_EVIDENCE`, `ELIGIBLE_COUNT:0` |
| `G_FUNDAMENTAL_MARKET_CONTEXT` | `UNAVAILABLE` | **0** (`0` / `0`) | `0` / `0` / `0` / `0` | `NO_VERIFIED_VARIANT_SOURCE_EVIDENCE`, `ELIGIBLE_COUNT:0` |

---

## 3. Materialized Artifact Summary (`A_STRUCTURAL_BASELINE`)

- **Run Directory:** `~/.config/ipo-radar/experiments/task09a/runs/exchange-native-v1-a_structural_baseline-e3fd1f7b1594`
- **Content Hash:** `e3fd1f7b159469a7a9b732925d5731d3554ff5ed075cb87a6a7238bb79516191`
- **Built At (UTC):** `2026-12-14T09:43:35.364736+00:00`
- **Output Rows:** `dataset.parquet` (`2,742` unique IPO events), `eligible_unique_ipos=1,147`, `rejected_unique_ipos=1,616`, `quarantine.parquet` (`213`: `PLACEHOLDER_ZERO=90`, `UNRESOLVED=121`, `CONFLICTING_DATES=1`, `IMPOSSIBLE_OHLC_HIGH_LT_LOW=1`)
- **Feature Order (`14` allowed predictors):** `issue_size_m`, `lot_size`, `fresh_issue_pct`, `ofs_pct`, `price_low`, `price_high`, `price_midpoint`, `price_band_width_pct`, `idx_ret_5d`, `idx_ret_10d`, `idx_ret_20d`, `idx_vol_20d`, `idx_drawdown_60d`, `vix_level`
- **Quality Audit:** `eligible=True`, `failed_checks=[]`, `passed_checks=12`, `warning_checks=['archival_baseline_unverified_timestamps', 'ineligible_row_price_or_ohlc_anomaly']`
- **Leakage Audit:** `passed=True`, `violations=0`, `passed_checks=['prohibited_columns_and_allowlist', 'temporal_causality_with_unverified_archival_metadata', 'target_and_alias_isolation', 'provenance_lineage', 'cross_fold_isolation']`
- **Artifact SHA-256 Highlights:**
  - `dataset.parquet`: `420c9b52512476bfb2095dcf823a4bd39167f51ba6d63d9cf0f3092e40f27e00`
  - `features.parquet`: `0d52cd787355ee174cd4d949e346641728765e77d404b28262e66f4b773b8622`
  - `labels.parquet`: `1af7498661e038b6441340d0c695337e61572e749f61fe05f488245abb561d1d`
  - `eligibility.parquet`: `5ebc1a63b38e47b46b708bc3bf32c09bd4742391f1e4874b762555bac52477db`
  - `quarantine.parquet`: `f13ba2e60bf5eaa98fcdaafc785ed8d9a3d4e01fade76a35ef34dff465517a7b`
  - `split_manifest.json`: `bbaa10ff613ba2ebe9f9836d2ede898fbc08391323e1e8d2dc15acb2927abe0d`

---

## 4. Build Performance & Diagnostic Summary

- **Original bottleneck:** Uncached per-call filtering of `46,219` `indices.parquet` rows in `point_in_time_context` (~`0.32 s` bare / ~`1 s` under `tracemalloc`) plus O(N²) loops in `reconcile_identities` (`7.11 s`) pushed full builds past `65` minutes.
- **Optimized full build (`2,787` India rows -> `2,742` clusters):** `total_s = 42.3412 s` (`inventory_s=0.4591`, `reconstruction_s=1.4882`, `identity_s=6.476`, `index_prepare_s=4.3299`, `features_s=10.6901`, `audit_s=7.3161`, `readiness_s=9.8697`, `materialization_s=0.0827`, `verification_s=0.0066`), `peak_memory_mb=45.15 MB`, `output_bytes=995,691`.
- **Provenance integrity fix:** Removed post-hoc clearing of `first_available_utc` in `materialize.py`, excluded archival build timestamps (`2026-12-12`) from identity `decision_timestamp`, distinguished `local_materialization_utc` from verified pre-cutoff source availability, scoped `holidays` strict-day checking to calendared years (`2026`), and merged trailing-whitespace/cluster member metadata consistently across `materialize.py` and `coverage.py`.

---

## 5. Linked Documentation & Next Operational Steps

- **Full workstream reports:** [`HISTORICAL_DATA_INVENTORY.md`](../HISTORICAL_DATA_INVENTORY.md), [`HISTORICAL_RECONSTRUCTION_REPORT.md`](../HISTORICAL_RECONSTRUCTION_REPORT.md), [`IPO_IDENTITY_RESOLUTION.md`](../IPO_IDENTITY_RESOLUTION.md), [`IDENTITY_RECONCILIATION_REPORT.md`](../IDENTITY_RECONCILIATION_REPORT.md), [`EXCHANGE_SUBSCRIPTION_FEATURES.md`](../EXCHANGE_SUBSCRIPTION_FEATURES.md), [`SUBSCRIPTION_FEATURE_COVERAGE.md`](../SUBSCRIPTION_FEATURE_COVERAGE.md), [`PROSPECTUS_FEATURES.md`](../PROSPECTUS_FEATURES.md), [`FUNDAMENTAL_FEATURE_COVERAGE.md`](../FUNDAMENTAL_FEATURE_COVERAGE.md), [`EXCHANGE_DATA_QUALITY_REPORT.md`](../EXCHANGE_DATA_QUALITY_REPORT.md), [`EXCHANGE_LEAKAGE_AUDIT.md`](../EXCHANGE_LEAKAGE_AUDIT.md), [`TRAINING_READINESS_REPORT.md`](../TRAINING_READINESS_REPORT.md), [`EXCHANGE_DATASET_COVERAGE.md`](../EXCHANGE_DATASET_COVERAGE.md), [`CHRONOLOGICAL_SPLIT_PLAN.md`](../CHRONOLOGICAL_SPLIT_PLAN.md), [`DATA_ACQUISITION_PRIORITIES.md`](../DATA_ACQUISITION_PRIORITIES.md).
- **Recommended next steps:**
  1. Benchmark `A_STRUCTURAL_BASELINE` across its `24` strict point-in-time chronological folds against `07d.1-research-v1` (in a future research task).
  2. Begin continuous read-only/independent timestamped observation capture (`nse` primary + `bse` importer + RHP/DRHP `filing-import` manifests) to populate `C_NSE_NATIVE`, `D_BSE_NATIVE`, `F_SUBSCRIPTION_TRAJECTORY`, and `G_FUNDAMENTAL_MARKET_CONTEXT`.
