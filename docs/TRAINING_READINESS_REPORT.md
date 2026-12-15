# Training Readiness Report (Task 09A.6)

Evaluated strictly offline and read-only across `data/processed/ipos.audited-v2.parquet`, `data/processed/label_quarantine.parquet`, `data/processed/indices.parquet`, and `$IPO_RADAR_CONFIG/{state.sqlite,observation_store.sqlite,filing_import.sqlite}` using `ipo_radar.data.exchange_native.coverage` (`evaluate_all_variants`, `build_chronological_splits`) and `ipo_radar.data.exchange_native.readiness` (`assess_all_variants`).

- **Read-only / Network Calls:** `0` network calls; zero protected artifacts modified.
- **Sample Unit:** Unique reconciled India IPO listing event (`canonical_ipo_id`), never repeated snapshot rows.
- **Synthetic Fixtures / Retired GMP:** Strictly excluded (`0` synthetic fixtures included, `0` GMP features).

---

## 1. Readiness Decision Summary Across All 7 Candidate Variants

| Variant | Readiness State | Ready for Benchmarking | Semantics Established | Eligible Unique IPOs (`IN_MAIN` / `IN_SME`) | Date Range | Blocker / Caveat Codes |
| :--- | :--- | :---: | :---: | ---: | :--- | :--- |
| `A_STRUCTURAL_BASELINE` | `READY_FOR_BASELINE_RESEARCH` | Yes | Yes | **1,147** (`527` / `620`) | `2009-07-16` to `2026-10-08` | None (note partial `price_band` `32.3%`, `fresh_issue_pct` `62.6%`) |
| `B_EXISTING_CONSOLIDATED_BENCHMARK` | `READY_FOR_EXPERIMENTAL_BENCHMARKING` | Yes *(reference only)* | Yes *(static reference)* | **2,148** (`593` / `1,555`) | `2009-07-16` to `2026-10-08` | `REFERENCE_ONLY_NOT_EXCHANGE_NATIVE`, `STATIC_POST_HOC_ARCHIVE`, `RAW_INPUTS_UNAVAILABLE` |
| `C_NSE_NATIVE` | `UNAVAILABLE` | No | Yes | **0** (`0` / `0`) | `None` | `NO_VERIFIED_VARIANT_SOURCE_EVIDENCE`, `ELIGIBLE_COUNT:0` |
| `D_BSE_NATIVE` | `UNAVAILABLE` | No | Yes | **0** (`0` / `0`) | `None` | `NO_VERIFIED_VARIANT_SOURCE_EVIDENCE`, `ELIGIBLE_COUNT:0` |
| `E_VERIFIED_CONSOLIDATED_EXCHANGE` | `INSUFFICIENT_SOURCE_EVIDENCE` | No | **No** | **0** (`0` / `0`) | `None` | `SEMANTICS_NOT_ESTABLISHED`, `NO_VERIFIED_ELIGIBLE_EVENTS` |
| `F_SUBSCRIPTION_TRAJECTORY` | `UNAVAILABLE` | No | Yes | **0** (`0` / `0`) | `None` | `NO_VERIFIED_VARIANT_SOURCE_EVIDENCE`, `ELIGIBLE_COUNT:0` |
| `G_FUNDAMENTAL_MARKET_CONTEXT` | `UNAVAILABLE` | No | Yes | **0** (`0` / `0`) | `None` | `NO_VERIFIED_VARIANT_SOURCE_EVIDENCE`, `ELIGIBLE_COUNT:0` |

---

## 2. Explicit Answers to the 6 Readiness Questions

### Q1. Why do `3,569` global audited clean open labels not equal exchange-native India training examples?
1. **Non-India jurisdiction separation (`-2,146` rows / `-1,376` clean open labels):** `ipos.audited-v2.parquet` holds `4,933` global rows (`US=1,721`, `HK=323`, `OTHER=102`, `IN=2,787`). Removing non-India markets leaves `2,787` India rows (`2,193` clean row-level open labels).
2. **Identity deduplication & conflict/ambiguity filtering (`2,787` rows -> `2,742` reconciled events + `21` legacy `state.sqlite` keys = `2,763` unique IDs):** `reconcile_identities` collapses `45` duplicate/alias rows (`2,742` unique India historical events) and quarantines/excludes `238` unique events (`208` quarantined outcome events, `1` `conflicting_dates` identity, `29` `ambiguous` fuzzy-name clusters), plus `356` non-quarantined missing/invalid-price outcomes, leaving `2,148` consolidated historical events (`B_EXISTING_CONSOLIDATED_BENCHMARK`).
3. **Zero exchange-native PIT subscription or statutory filing depth in local stores:** All `2,787` India parquet rows are static post-hoc summaries (`531` `historical_final_only`, `2,045` `historical_timestamp_unknown`, `211` `quarantined`) with `raw_inputs_available=False`. Local `state.sqlite` has `968` snapshot rows across `21` `ipo_id`s, **all** marked `legacy_unknown` (`0` genuine pre-cutoff observations). Both `observation_store.sqlite` and `filing_import.sqlite` are absent (`0` rows). Consequently, `C`, `D`, `E`, `F`, and `G` each have **`0`** eligible unique IPOs.

### Q2. Which variants are genuinely usable right now, and for what purpose?
- **`A_STRUCTURAL_BASELINE` (`READY_FOR_BASELINE_RESEARCH`):** Ready for strict point-in-time pre-issue baseline modeling using structural terms (`issue_size_m`, `lot_size`, `price_ref`, schedule) and strict-PIT `indices.parquet` market context across `1,147` unique India IPOs (`527` Mainboard, `620` SME) and `24` chronological walk-forward folds (`min_train_events=30`), with **zero subscription dependence**.
- **`B_EXISTING_CONSOLIDATED_BENCHMARK` (`READY_FOR_EXPERIMENTAL_BENCHMARKING`):** Retained strictly as an experimental historical benchmark reference (`07d.1-research-v1`, `2,148` unique India IPOs). It is **not** exchange-native PIT evidence (`raw_inputs_available=False`, static post-hoc summaries).
- **`C_NSE_NATIVE`, `D_BSE_NATIVE`, `E_VERIFIED_CONSOLIDATED_EXCHANGE`, `F_SUBSCRIPTION_TRAJECTORY`, `G_FUNDAMENTAL_MARKET_CONTEXT`:** Blocked (`UNAVAILABLE` / `INSUFFICIENT_SOURCE_EVIDENCE`, `ready_for_benchmarking=False`) until genuine timestamped exchange observations and verified statutory RHP filings are collected.

### Q3. What are the per-variant coverage counts, market splits, outcome distributions, and completeness?
Detailed per-variant tables (year, window, exchange, outcome breakdown, and feature completeness) are reported in [`EXCHANGE_DATASET_COVERAGE.md`](EXCHANGE_DATASET_COVERAGE.md). Key summary:
- `A_STRUCTURAL_BASELINE`: `1,147` eligible (`527` `IN_MAIN`, `620` `IN_SME`); outcomes: `946` positive, `201` negative, `0` `verified_flat`, `68` source-ready missing outcomes; `100.0%` completeness on `issue_size_m`, `lot_size`, `price_ref`, `idx_ret_5d`, `idx_ret_20d`, `idx_vol_20d`; `98.8%` `vix_level`; `62.6%` `fresh_issue_pct`; `32.3%` `price_band`.
- `B_EXISTING_CONSOLIDATED_BENCHMARK`: `2,148` eligible (`593` `IN_MAIN`, `1,555` `IN_SME`); outcomes: `1,711` positive, `437` negative, `0` `verified_flat`, `356` missing outcomes.
- `C`/`D`/`E`/`F`/`G`: `0` eligible events (`0` Mainboard, `0` SME).

### Q4. What research sample criteria are proposed, and how sensitive are readiness verdicts?
The `proposed_criteria` in `readiness.py` are **pragmatic research heuristics, not physical laws** (`is_physical_law=False`):
- Exploratory minimum: `n >= 30` unique IPOs.
- Proposed benchmark minimum: `n >= 100` unique IPOs, with `>= 30` in at least one evaluated segment (`IN_MAIN` or `IN_SME`).
- Temporal depth: `>= 2` distinct chronological test years/folds.
- Outcome diversity: `>= 5` positive and `>= 5` negative clean outcomes.
- Semantics & integrity: `semantics_established=True`, leakage audit passed, quality checks passed.

**Threshold Sensitivity Analysis:**
- Raising `min_train_events` on `A_STRUCTURAL_BASELINE` from `30` to `100` reduces expanding-window folds from `24` (`2011–2026` Mainboard, `2018–2025` SME) to `17` (`2017–2026` Mainboard, `2019–2025` SME), while keeping `A_STRUCTURAL_BASELINE` firmly `READY_FOR_BASELINE_RESEARCH`.
- Requiring `price_band` (`price_low`/`price_high`) AND `fresh_issue_pct` simultaneously on `A_STRUCTURAL_BASELINE` drops eligible events from `1,147` (`527` Mainboard, `620` SME) to `281` — still above `n=100`, so `A_STRUCTURAL_BASELINE` remains viable even under strict term completeness, though with much sparser SME depth.
- For `C`, `D`, `E`, `F`, and `G`, observed `n=0` fails every threshold (`n>=30`, `n>=100`, `>=2` years) identically — no threshold tuning can or should make empty variants `READY`.

### Q5. How are chronological splits constructed and verified leak-free?
See [`CHRONOLOGICAL_SPLIT_PLAN.md`](CHRONOLOGICAL_SPLIT_PLAN.md). All splits in `build_chronological_splits` use expanding chronological windows (`step_by="year"`), deduplicate by `canonical_ipo_id`, separate `IN_MAIN` from `IN_SME`, and strictly enforce `outcome_available_utc < fold_cutoff_utc` (`24` verified folds for `A` at `min_train_events=30`; `17` folds at `min_train_events=100`; `29` folds for `B`).

### Q6. What data acquisitions are needed to unblock `C`–`G` and upgrade `A`?
See [`DATA_ACQUISITION_PRIORITIES.md`](DATA_ACQUISITION_PRIORITIES.md) for the prioritized acquisition roadmap (without fabricated collection timelines).
