# Historical Data Inventory (Task 09A.1)

Strictly offline, read-only inventory generated via `ipo_radar.data.exchange_native.inventory.inventory_historical_sources()` (`read_only=True`, `network_calls=0`). All counts, date ranges, and SHA-256 digests below were measured directly from local artifacts in `data/processed/`, `data/raw/`, and `$IPO_RADAR_CONFIG/` (`~/.config/ipo-radar/`).

## 1. Processed Parquet Artifacts (`data/processed/`)

| File | Kind | Format / Schema | Rows | Unique IPOs | Date Range | Size (bytes) | SHA-256 (prefix) | GMP Columns |
|---|---|---|---|---|---|---|---|---|
| `ipos.audited-v2.parquet` | Consolidated IPO table | Parquet (`schema v2`, `task04.1-v2`, `v2-cf5d68dc`) | 4,933 | 4,933 | Listing `2009-03-02` to `2026-10-09`; Open `2007-10-29` to `2026-09-30` | 532,705 | `9b319ffcd14c80cc...` | `[]` (retired) |
| `ipos.parquet` | Consolidated IPO table (byte-identical mirror of audited v2) | Parquet (`schema v2`, `task04.1-v2`, `v2-cf5d68dc`) | 4,933 | 4,933 | Listing `2009-03-02` to `2026-10-09`; Open `2007-10-29` to `2026-09-30` | 532,705 | `9b319ffcd14c80cc...` | `[]` (retired) |
| `indices.parquet` | Daily market & volatility indices | Parquet (3 cols: `date`, `symbol`, `close`) | 46,219 | — (9 symbols) | `2005-01-03` to `2026-12-11` | 416,717 | `3cecdd8d7b7db8cb...` | `[]` |
| `label_quarantine.parquet` | Quarantined open-gain candidates | Parquet (13 cols) | 389 | 389 | Listing `2009-03-02` to `2026-10-05` | 21,499 | `743383bce3fbb5f2...` | `[]` |

### Market & Label Summary in `ipos.audited-v2.parquet`

- **Total rows:** `4,933` across 5 markets: `IN_SME` (`1,758`), `US` (`1,721`), `IN_MAIN` (`1,029`), `HK` (`323`), `OTHER` (`102`).
- **India subset (`IN_MAIN` + `IN_SME`):** `2,787` rows (`2,787` unique `ipo_id`s; `1,029` Mainboard + `1,758` SME).
- **Clean open labels (`list_open_gain_pct` non-null & valid per `valid_open_label_mask`):** `3,569` global (`2,193` India = `608` `IN_MAIN` + `1,585` `IN_SME`; `1,376` non-India = `1,093` `US` + `283` `HK` + `0` `OTHER`).
- **Verified flat (`0.0%`) open labels:** `0` (raw HF/Kaggle archives are absent locally, so all `389` exact-zero open candidates are separated into `label_quarantine.parquet`: `218` `placeholder_zero`, `171` `unresolved`).
- **Finite close labels (`list_close_gain_pct`):** `3,893` global (`2,242` India = `682` `IN_MAIN` + `1,560` `IN_SME`; `1,651` non-India = `1,257` `US` + `293` `HK` + `101` `OTHER`).
- **Index series in `indices.parquet`:** `NASDAQ_COMP` (`5,479`), `SP500` (`5,479`), `NIFTY50` (`5,439`), `SENSEX` (`5,397`), `HSI` (`5,364`), `SHCOMP` (`5,282`), `VIX` (`4,901`), `NYSE_COMP` (`4,674`), `INDIAVIX` (`4,204`).

### JSON Manifests & Reports (`data/processed/`)

| File | Size (bytes) | SHA-256 (prefix) | Key Fields |
|---|---|---|---|
| `dataset_manifest.json` | 1,913 | `6a4aa9e8a5e2494d...` | `manifest_version=1`, `audit_policy_version=task04.1-v2`, `dataset_version=v2-cf5d68dc`, `gmp_retired=true`, `raw_inputs_available=false`, `row_count=4933`, `clean_open_count=3569`, `quarantine_count=389` |
| `label_audit.json` | 17,062 | `c7e6ec8750844e7d...` | `generated_at_utc=2026-12-12T07:34:08Z` |
| `COVERAGE.md` | 6,165 | `ec64b9ffa21856bf...` | Build & missingness summary |
| `LABEL_AUDIT.md` | 5,255 | `3e797e247b6f51b5...` | Task 04 aggregate label audit report |

## 2. India Field Usability (`2,787` India Rows in `ipos.audited-v2.parquet`)

| Field / Layer | Total India (`2,787`) | `IN_MAIN` (`1,029`) | `IN_SME` (`1,758`) | Notes |
|---|---|---|---|---|
| `open_date` | 1,564 | 739 | 825 | Date-only (no observation timestamp) |
| `close_date` | 1,559 | 738 | 821 | Date-only (`1,557` have both `open_date` & `close_date`) |
| `listing_date` | 2,787 | 1,029 | 1,758 | Complete across India rows |
| `issue_price` (`> 0`) | 2,782 | 1,024 | 1,758 | 5 Mainboard rows missing/invalid denominator |
| `list_open_gain_pct` (clean) | 2,193 | 608 | 1,585 | Excludes 211 quarantined, 378 missing, 5 invalid denom |
| `list_close_gain_pct` (finite) | 2,242 | 682 | 1,560 | Static consolidated close return |
| `issue_size_m` (`> 0`) | 2,688 | 935 | 1,753 | Structural size |
| `lot_size` (`> 0`) | 2,385 | 738 | 1,647 | Structural lot size |
| `price_low` / `price_high` (both `> 0`) | 562 | 414 | 148 | Price band |
| `fresh_issue_pct` (`0..100`) | 930 | 596 | 334 | Issue split |
| `ofs_pct` (`0..100`) | 203 | 133 | 70 | Offer for sale share |
| `exchange` tokens present | 1,194 | 738 | 456 | Selected exchange: `NSE=972`, `BSE=222`, `unknown=1,593` |
| `symbol` present | 1,115 | 720 | 395 | Exchange ticker symbol |
| Any category subscription (`sub_*`) | 1,573 | 1,002 | 571 | `sub_qib=945`, `sub_nii=913`, `sub_snii=357`, `sub_bnii=357`, `sub_retail=1,365`, `sub_employee=272`, `sub_shareholder=8`, `sub_total=1,415` |
| Any day-wise subscription (`sub_*_d1..3`) | 986 | 415 | 571 | `sub_total_d1=959`, `sub_total_d2=971`, `sub_total_d3=641` (no capture clock) |
| Fundamental columns (`pe_issue`, `roe`, `roce`, `debt_equity`, `revenue_growth_pct`, `pat_margin_pct`, `is_loss_making`, `anchor_pct`, `n_underwriters`, `mcap_issue_usd_m`) | **0** | **0** | **0** | **Zero historical fundamental coverage** |
| Market context (`idx_ret_5d`, `idx_ret_20d`, `idx_vol_20d`) | 1,564 | 739 | 825 | `vix_level=1,542`, `idx_ret_issue_window=1,557` |
| Genuine timestamped pre-cutoff observations | **0** | **0** | **0** | Static parquet has no observation timestamps |

## 3. Raw Local Sources (`data/raw/`)

| Directory | Exists | Files | Bytes | Date Bounds | Status / Role |
|---|---|---|---|---|---|
| `data/raw/nse/` | Yes | 12 (`10` `bid-*.json`, `ipo-current-issue.json`, `public-past-issues.json`) | 20,512 | mtime `2026-11-03T16:44:31Z` to `2026-12-14T07:22:31Z` | Local-only NSE JSON captures (recent/test fixtures, not multi-year archive) |
| `data/raw/chittorgarh/` | Yes | 59 (`.html`) | 19,114,450 | mtime `2026-11-03T16:44:37Z` to `2026-12-14T07:22:34Z` | Local-only Chittorgarh HTML captures (recent/test fixtures, not multi-year archive) |
| `data/raw/gmp/` | Yes | 125 (`investorgain`: 32, `ipocentral`: 31, `ipopremium`: 31, `ipowatch`: 31) | 32,085,786 | Filenames `20261102T065934Z` to `20261103T165347Z` | **Excluded historical artifact** (Task 03 GMP retirement; never ingested into features/models) |
| `data/raw/hf_indian_ipo/` | No | 0 | 0 | — | Absent in workspace checkout |
| `data/raw/kaggle/` | No | 0 | 0 | — | Absent in workspace checkout |
| `data/raw/iposcoop/` | No | 0 | 0 | — | Absent in workspace checkout |

## 4. Private SQLite Stores & Backups (`$IPO_RADAR_CONFIG/`)

Inspected strictly read-only via `?mode=ro` SQLite URIs (zero mutations, zero WAL/SHM creation):

| Store | Exists | Size (bytes) | SHA-256 (prefix) | Tables & Measured Counts | Timestamp Provenance |
|---|---|---|---|---|---|
| `state.sqlite` | Yes | 503,808 | `21b675a7d62b9a4d...` | `live_subscription_snapshots`: 968 rows (21 unique `ipo_id`s; `chittorgarh`: 896, `nse`: 72); `live_snapshot_coverage`: 0; `live_snapshot_migrations`: 1 (schema v2) | `observed_at_utc` `2026-11-02T07:00:12Z` to `2026-11-03T16:44:57Z`; **100% (`968/968`) marked `timestamp_provenance='legacy_unknown'`, `event_kind='legacy'`**; genuine pre-cutoff v2 observations = **0** |
| `observation_store.sqlite` | No | — | — | — | Not yet populated |
| `filing_import.sqlite` | No | — | — | — | Not yet populated |
| `research_ledger.sqlite` | Yes | 73,728 | `b862c54a213c4967...` | `ledger_migrations`: 1, `ledger_audit_events`: 1, all forecast/experiment tables: 0 | Empty initialized ledger |
| `outcomes.sqlite` | No | — | — | — | Not yet populated |
| `shadow_scheduler.sqlite` | Yes | 65,536 | `75759d960e76c330...` | `scheduler_meta`: 1, all lease/schedule/telemetry tables: 0 | Empty initialized scheduler |

- **Backups (`$IPO_RADAR_CONFIG/backups/`):** `21` files totaling `2,471,851` bytes (including `ipos.pre-task04_1.20261212T073201Z.parquet`, SHA-256 `2b9d0fd03d443ee0...`, matching `source_dataset_sha256` in `dataset_manifest.json`; `state.sqlite.pre-task01.20261212T060412Z.bak`, SHA-256 `9b4bccdf36d580bf...`; `indices.parquet.20261214T054024Z.bak`, SHA-256 `198c77b997c13638...`; and bundle snapshots `bundle-20261214T050133Z-d39218/`, `bundle-20261214T050158Z-dbe85d/`).

## 5. Provenance, Limitations, and Licensing Notes

1. **HuggingFace `sohomghosh/Indian_IPO_datasets`:** Licensed **CC BY-NC-SA 4.0** (personal, non-commercial use only; derived tables inherit share-alike restrictions). Originates from `chittorgarh.com`; legacy GMP workbooks are retired and excluded. Raw `.xlsx` archives are absent in this checkout.
2. **Kaggle Static Snapshots:** Mixed licenses across loaders (`CC0-1.0`, `CC-BY-SA-4.0`, `DbCL-1.0`, `MIT`, `Apache-2.0`, `CC-BY-NC-SA-4.0`, and `"other"` personal/research-only terms for `rohandeogaonkar` and `warcoder`). All are static post-hoc snapshots without intraday capture clocks, and raw archives are absent locally.
3. **NSE / Chittorgarh Local Raw Captures (`data/raw/{nse,chittorgarh}`):** Local-only personal research artifacts subject to exchange/publisher terms; non-redistributable; cover only a small recent set of issues/fixtures.
4. **GMP Artifacts (`data/raw/gmp/`):** Strictly excluded historical artifacts retired under Task 03.
