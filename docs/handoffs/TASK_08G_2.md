# Task 08G.2 Handoff — Provider Resilience, NSE-First Architecture Audit, and Activation Status

## Status Summary

- **Final Activation State:** **BLOCKED** (strict activation gate preserved; `EXP_08B2_PRIMARY` remains unregistered/inactive; soak and scheduler remain stopped).
- **Root Blocker:** `chittorgarh` remains `stale_data` (`2026-12-11T11:37:00+00:00` / `2026-12-11T17:07:00+05:30`, `66.67h` old across all `5` active IPOs).

## 1–2. Latest Live Provider Verification (`2026-12-14T06:16:56Z` / `11:46:56 IST`)

- **Command:** `ipo research collection verify-live --json` -> exit `1` (`status: "stale_data"`, `verified: false`, `network_calls: 3`).
- **NSE (`nse`):** `healthy` (`connectivity_ok: true`, `parser_compatible: true`, `0` parser failures, `12` total rows: `4` active `IN_MAIN`, `2` upcoming, `6` closed). All `4` active IPOs (`social worth technologies`, `lalbaba engineering`, `atomberg technologies`, `oravel stays`) updated `2026-12-14T06:14:38+00:00` (`11:44:38 IST`, age `138.19s`).
- **Chittorgarh (`chittorgarh`):** `stale_data` (`connectivity_ok: true`, `parser_compatible: true`, `0` parser failures, `0` skipped pages, latency `36,055.83ms`, `34` rows: `5` active, `13` upcoming, `16` closed). All `5` active IPOs report stale `2026-12-11T11:37:00+00:00` (`17:07:00 IST`, age `239,996.19s`).
- **Market Indices:** `fresh` (`recent_history_complete: true`, `0` missing sessions through `2026-12-11`; `NIFTY50`: `5,439` rows, `INDIAVIX`: `4,204` rows).

## 3–11. Audit Findings (`07d.1-research-v1`, Coverage & Semantic Equivalence)

- **Coverage Discrepancy (`NSE: 4` vs `Chittorgarh: 5`):** `4` overlapping `IN_MAIN` dual-listed issues (`FIBE`, `LALBABA`, `ATOMBERG`, `PRISMOYO`), plus `1` **BSE-only `IN_SME`** (`govindah nutrition`) absent from NSE. `OYO` (`/ipo/oyo-ipo/2843/`) maps cleanly to `Oravel Stays` (`PRISMOYO` / `oravel stays`). Across all `34` CG rows: `5` active (`4` `IN_MAIN`, `1` BSE-SME), `13` upcoming (`7` `IN_MAIN`, `3` BSE-SME, `3` NSE-SME), `16` closed (`8` `IN_MAIN`, `4` BSE-SME, `4` NSE-SME).
- **Frozen Model Features (`83` total):** `28` `pre_open`, `37` `day1`, `56` `day2`, `83` `close` (`pre_listing` reuses `close`).
  - **`59` Chittorgarh-dependent features:** `lot_size`, `log_issue_size_m`, `fresh_issue_pct`, `ofs_pct`, `listing_month`, `listing_weekday`, `days_close_to_listing` (`nse.py` sets `lot_size`, `issue_size_m`, `fresh_issue_pct`, `ofs_pct`, `listing_date` to `None`), plus all `54` subscription/dynamics/quality features (`log_sub_*`, `ratio_*`, `delta_*`, `momentum_*`, `obs_count_*`, `missing_sub_*`).
  - **`7` NSE-available `IN_MAIN` features:** `log_price_ref`, `price_band_width_pct`, `missing_price_band_flag`, `missing_schedule_flag`, `timestamp_reliability`, `market`, `exchange` (often absent on `IN_SME`).
  - **Other sources:** `6` official index features (`indices.parquet`), `7` local causal historical regime features (`ipos.audited-v2.parquet`), `4` derived flags/gap indicators.
- **BSE & Official Alternatives (`docs/ALTERNATIVE_DATA_SOURCES.md`):**
  - BSE covers BSE-only SMEs (`Govindah Nutrition`), lacks a public REST API, uses protected ASPX/XHR endpoints, and has unverified denominator parity. SEBI DRHP/RHP PDFs provide authoritative pre-open structural metadata without subscription data; RTAs (KFintech / Link Intime) cover post-close allotment only.
- **Semantic Non-Equivalence (`docs/SOURCE_EQUIVALENCE_REPORT.md`):**
  - Direct substitution of NSE `/api/ipo-bid-details` into `07d.1-research-v1` is **invalid**: (a) NSE reflects NSE-only book demand vs consolidated `NSE + BSE` (`FIBE` Dec 14 NSE `sub_qib=0.357x`, `sub_total=0.199x` vs Dec 11 CG `1.20x`, `0.39x`; `LALBABA` NSE `sub_qib=0.0063x` vs CG `0.07x`), and (b) NSE frequently includes Anchor shares in offered denominators (`ATOMBERG` NSE `qib_offered=31,307,679` vs CG `21,301,913`; `PRISMOYO` NSE `837,250,000` vs CG `772,846,153`).

## 12–15. Resilience Design, Simulation, and Architecture Recommendation

- **Implementation:** `src/ipo_radar/live/provider_resilience.py` and read-only CLI `ipo research providers capabilities --json` (`src/ipo_radar/cli/commands/research.py`), classifying `7` provider states and `4` operational modes (`MODE_A_FULL_COVERAGE` through `MODE_D_ABSTENTION`). On the current workspace state, `capabilities --json` reports `operational_mode = "MODE_C_OBSERVATION_ONLY"`, `nse = "HEALTHY"`, `chittorgarh = "STALE"`, `market_indices = "HEALTHY"`, `eligible_ipo_count = 0`, `network_calls = 0`, `mutated = false`.
- **Simulation Verification (`tests/test_task08g_2.py`):** All `24` failure/outage/equivalence scenarios + CLI contract verification passed (`25` test cases, isolated temp dirs, zero network calls, checksum-verified immutability).
- **Recommendation (`docs/ADR_PROVIDER_RESILIENCE.md`):** Adopt **Option 4** — record valid raw single-provider observations cleanly with provenance while keeping frozen `07d.1-research-v1` forecasting in strict `MODE_A` / `MODE_D_ABSTENTION`. **NSE-only predictions are NOT valid under `07d.1-research-v1`**, so any future NSE-first or NSE+BSE model must be packaged as a **new separately versioned research experiment**.

## 16–19. Strict Readiness, Verification & Checksums

- **Strict Readiness (`EXP_08B2_PRIMARY`):** Exit `2` (`ready_for_operator_activation = false`, `blocker_reason_codes = ["insufficient_provider_verification_evidence", "no_registered_experiment"]`; `17` checks passing, `6` pending). Scheduler `idle` (`leases = {}`), `soak_status = "not_started"`, `experiments = []`.
- **Verification Results (after final code edit):**
  - Full Python suite (`pytest -q --tb=short`): **`901 passed`** in `783.77s` (`0` failed, `0` skipped).
  - GUI server tests (`node --test gui/server/index.test.mjs`): **`4 passed`**, `0 failed`.
  - GUI production build (`npm --prefix gui run build`): **`✓ built in 152ms`**.
  - Whitespace / formatting (`git diff --check`): **clean** (exit `0`).
- **Protected SHA-256 Checksums (Verified Unchanged):**
  - `models/bundle.joblib`: `eae5ac9a311c458200041c50577425530035f9b0ec5d58dd2f40d549d9dff190`
  - `data/processed/ipos.audited-v2.parquet`: `9b319ffcd14c80ccc93b6903f5765f432bc0f545e13f0f0c4a2c02b8b64eeacb`
  - Private `research_bundle.joblib`: `c1af636ea4de11838c3716c5e072e8de9d23d883262f541786dec2b98ffaa740`
  - Private `bundle_manifest.json`: `ad27870af031c8b09ee288fbdab60256aa65491bb2820df726c87ca9d9f0cfec`
