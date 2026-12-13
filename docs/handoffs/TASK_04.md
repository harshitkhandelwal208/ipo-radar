# Task 04 Handoff — Audit Training Labels

Reconstructed from Git history (`5ee4fa1`) and repository evidence during Task 04.1 remediation (`2026-12-12`).

## 1. Objective

Trace the India data builder and zero-handling policy, specify deterministic exchange selection (`NSE > BSE > MCX-SX`) and source priority before cross-source price comparisons, reconstruct opening returns as `100 * (listing_open / final_offer_price - 1)`, retain verified flat listings (`0.0%`), separate and quarantine placeholders, missing prices, invalid denominators, duplicates, and unresolved conflicts, and produce a reproducible aggregate audit (`docs/LABEL_AUDIT.md`) with sensitivity comparisons.

## 2. Implementation Summary

- Added `src/ipo_radar/data/label_audit.py` implementing:
  - Deterministic exchange selection (`normalize_exchange_tokens`, `select_primary_exchange` with `NSE > BSE > MCX-SX`).
  - Exact decimal-aware return reconstruction (`reconstruct_opening_return`) preventing rounding of sub-tick gains to `0.0%`.
  - Aggregate audit & sensitivity calculator (`aggregate_label_audit`, `compute_sensitivity`, `render_label_audit_markdown`).
  - Processed-table audit (`audit_processed_ipos`) classifying `valid_nonzero`, `verified_flat`, `placeholder_zero`, `missing_price`, `invalid_denominator`, `disputed`, and `unresolved`.
- Updated `src/ipo_radar/data/india.py` and `src/ipo_radar/data/india_sources.py` to apply exchange priority before pairwise price comparisons (`_resolve_price_field`), exclude secondary BSE quotes on dual-listed `BSE,NSE` issues when primary NSE quotes exist, quarantine conflicting/disputed rows, and retain verified flat openings (`verified_flat_multi_source` / `verified_flat_nse_ohlc`).
- Updated `src/ipo_radar/data/build.py` (`build_frame`, `build_all`) to respect `verified_flat` masks in `_sanity`, drop disputed rows from primary `list_open_gain_pct`, and emit `label_audit.json`, `LABEL_AUDIT.md`, and `label_quarantine.parquet`.
- Published `docs/LABEL_AUDIT.md` (audited against `data/processed/ipos.parquet` with `raw_india_available=False`), updated `docs/DATA_SOURCES.md`, `docs/data_sources/india.md`, and `CHANGELOG.md`.
- Added regression tests in `tests/test_label_audit.py`, `tests/test_build.py`, and `tests/test_data_india.py`.

## 3. Relevant Commit References

- **Starting commit:** `519cf20bff40867b74d6f6c0c3776d7b6d080123` (`519cf20`)
- **Implementation commit:** `5ee4fa1ab4e708009a694064cce50fa9d50b1679` (`5ee4fa1`, Complete Task 04: audit training labels, exchange selection, and quarantine)

## 4. Files Changed

From `git show 5ee4fa1 --stat`:
- `CHANGELOG.md`
- `docs/DATA_SOURCES.md`
- `docs/LABEL_AUDIT.md`
- `docs/data_sources/india.md`
- `src/ipo_radar/data/build.py`
- `src/ipo_radar/data/india.py`
- `src/ipo_radar/data/india_sources.py`
- `src/ipo_radar/data/label_audit.py`
- `tests/test_build.py`
- `tests/test_data_india.py`
- `tests/test_label_audit.py`

## 5. Tests and Actual Results

### Observed at Task 04 review / Task 04.1 remediation (`2026-12-12`):
- `tests/test_label_audit.py`, `tests/test_build.py`, `tests/test_data_india.py` pass on synthetic and fixture datasets (`IN_MAIN:433`, `IN_MAIN:15`, `IN_MAIN:138` verified flat `0.0%`; `IN_MAIN:356` quarantined as `disputed`).
- **Critical integration gap discovered after `5ee4fa1`:**
  1. `docs/LABEL_AUDIT.md` reported `3,569` clean opening labels (`216` placeholder zeros, `173` unresolved zeros, `0` verified flat due to missing raw archives), **but `data/processed/ipos.parquet` was never updated or replaced with an audited versioned artifact** — it still held `4,933` rows, `3,958` non-null `list_open_gain_pct`, `389` exact zeros, and `4` legacy `gmp_*` columns!
  2. Training, evaluation, hyperparameter search, and Kaggle paths (`model/train.py`, `evaluate.py`, `tune.py`, `search.py`, `experiments.py`, `release.py`, `kaggle.py`, `kaggle_job.py`, `cli/commands/ops.py`) still consumed `config.IPOS_PARQUET` without validating audit-policy version, GMP absence, or quarantine exclusion.
  3. Two degenerate all-zero bars with `list_close_gain_pct = NaN` (`IN_SME:44`, `IN_SME:442`) were classified as `unresolved` rather than `placeholder_zero` in `_classify_existing_zero_row`.
  4. **Cannot be independently verified:** Raw historical HuggingFace workbooks and Kaggle archives are absent in `data/raw/`, so the `171` non-placeholder exact-zero rows in the 4,933-row historical table (`IN_MAIN` 50, `IN_SME` 71, `US` 10, `HK` 40) cannot be independently re-verified against raw per-source quotes in this checkout.

## 6. Acceptance Criteria

- [x] Exchange selection (`NSE > BSE > MCX-SX`) and source priority specified and tested (`india.py`, `label_audit.py`).
- [x] Opening return reconstructed as `100 * (listing_open / final_offer_price - 1)` without sub-tick rounding loss.
- [x] Verified flat listings preserved in `india.py` + `build.py` pipeline (`tests/test_label_audit.py`).
- [x] Aggregate audit by segment, year, reason, and sensitivity published (`docs/LABEL_AUDIT.md`).
- [ ] Configured training Parquet updated and enforced across train/eval/search/Kaggle: **Blocked/Pending until Task 04.1 remediation**.

## 7. Outstanding Limitations

- Without local raw historical `.xlsx`/`.csv` archives in `data/raw/`, `audit_processed_ipos` cannot verify raw per-source `px_open` for the `171` non-placeholder exact-zero rows, so they remain conservatively excluded as `unresolved` (`NaN` in primary training) rather than guessed valid.

## 8. Rollback Procedure

- Revert commit `5ee4fa1` (`git revert 5ee4fa1`) to restore pre-Task-04 `data/india.py`, `data/build.py`, and remove `data/label_audit.py` / `docs/LABEL_AUDIT.md`.

## 9. Dependencies for the Next Task

- Task 04.1 (`Remediation and handoff verification`) resolves the training dataset discrepancy, enforces input validation across all training/search/Kaggle paths, fixes total-outage snapshot coverage in `live/merge.py`, and completes collection readiness + handoffs before Task 05 begins.

## 10. Final Decision

**PENDING REMEDIATION (completed in Task 04.1)** — Label-audit logic and fixture tests passed in `5ee4fa1`, but production training inputs remained unaudited (`3,958` labels / `389` zeros / `gmp_*` columns) until Task 04.1.
