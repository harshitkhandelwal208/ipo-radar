# Chronological Split Plan (Task 09A.6)

Implemented in `ipo_radar.data.exchange_native.coverage.build_chronological_splits()` and aligned with `ipo_radar.model.walkforward.strict_pit_train_mask()`.

---

## 1. Non-Negotiable Chronological Guarantees

1. **Zero Random Splits:** All evaluation folds step strictly forward in time (`step_by` in `{"year", "quarter", "month"}`).
2. **Unique Event Deduplication & Zero Cross-Fold Overlap:** Records are deduplicated by `canonical_ipo_id` before fold assignment (`set(train_ids).isdisjoint(set(test_ids))` verified on every fold).
3. **Strict Outcome-Before-Cutoff Causality:** Every training event satisfies `outcome_available_utc < fold_cutoff_utc`, where `fold_cutoff_utc = min(test_events.cutoff_utc)` and `outcome_available_utc` is `10:00 IST` on `listing_date`.
4. **Strict Market Separation (`IN_MAIN` vs `IN_SME`):** Mainboard and SME offerings are never pooled into shared folds or shared training denominators.

---

## 2. Measured Expanding-Window Folds for `A_STRUCTURAL_BASELINE` (`step_by="year"`)

- **At `min_train_events=30`:** **24** verified strict-PIT folds (`16` `IN_MAIN` folds covering `2011–2026`; `8` `IN_SME` folds covering `2018–2025`).
- **At `min_train_events=100`:** **17** verified strict-PIT folds (`10` `IN_MAIN` folds covering `2017–2026`; `7` `IN_SME` folds covering `2019–2025`).

### `IN_MAIN` Expanding Folds (`A_STRUCTURAL_BASELINE`, `min_train_events=30`)
| Fold ID | `fold_cutoff_utc` | Train Events | Test Events | Included at `min_train=100` |
| :--- | :--- | ---: | ---: | :---: |
| `IN_MAIN:2011` | `2011-01-10T04:15:00+00:00` | 46 | 25 | No |
| `IN_MAIN:2012` | `2012-02-22T04:15:00+00:00` | 73 | 6 | No |
| `IN_MAIN:2013` | `2013-02-01T04:15:00+00:00` | 79 | 2 | No |
| `IN_MAIN:2014` | `2014-04-21T04:15:00+00:00` | 81 | 4 | No |
| `IN_MAIN:2015` | `2015-04-21T04:15:00+00:00` | 85 | 10 | No |
| `IN_MAIN:2016` | `2016-02-02T04:15:00+00:00` | 95 | 16 | No |
| `IN_MAIN:2017` | `2017-01-23T04:15:00+00:00` | 111 | 18 | Yes |
| `IN_MAIN:2018` | `2018-01-10T04:15:00+00:00` | 129 | 12 | Yes |
| `IN_MAIN:2019` | `2019-01-23T04:15:00+00:00` | 141 | 9 | Yes |
| `IN_MAIN:2020` | `2020-03-02T04:15:00+00:00` | 152 | 9 | Yes |
| `IN_MAIN:2021` | `2021-01-25T04:15:00+00:00` | 161 | 37 | Yes |
| `IN_MAIN:2022` | `2022-03-29T04:15:00+00:00` | 198 | 23 | Yes |
| `IN_MAIN:2023` | `2023-03-01T04:15:00+00:00` | 221 | 51 | Yes |
| `IN_MAIN:2024` | `2024-01-09T04:15:00+00:00` | 272 | 81 | Yes |
| `IN_MAIN:2025` | `2025-01-06T04:15:00+00:00` | 352 | 88 | Yes |
| `IN_MAIN:2026` | `2026-01-09T04:15:00+00:00` | 441 | 86 | Yes |

### `IN_SME` Expanding Folds (`A_STRUCTURAL_BASELINE`, `min_train_events=30`)
| Fold ID | `fold_cutoff_utc` | Train Events | Test Events | Included at `min_train=100` |
| :--- | :--- | ---: | ---: | :---: |
| `IN_SME:2018` | `2018-01-22T04:15:00+00:00` | 67 | 75 | No |
| `IN_SME:2019` | `2019-01-08T04:15:00+00:00` | 141 | 36 | Yes |
| `IN_SME:2020` | `2020-01-15T04:15:00+00:00` | 178 | 20 | Yes |
| `IN_SME:2021` | `2021-02-08T04:15:00+00:00` | 198 | 47 | Yes |
| `IN_SME:2022` | `2022-01-18T04:15:00+00:00` | 245 | 95 | Yes |
| `IN_SME:2023` | `2023-01-04T04:15:00+00:00` | 336 | 156 | Yes |
| `IN_SME:2024` | `2024-01-09T04:15:00+00:00` | 496 | 112 | Yes |
| `IN_SME:2025` | `2025-01-07T04:15:00+00:00` | 608 | 12 | Yes |

*(Note: 2026 SME events in the audited parquet lack `open_date` / structural terms required for `A_STRUCTURAL_BASELINE`, yielding `0` `IN_SME:2026` test events in `A` vs `44` in `B_EXISTING_CONSOLIDATED_BENCHMARK`.)*

---

## 3. Reference & Blocked Variants

- **`B_EXISTING_CONSOLIDATED_BENCHMARK` (`min_train_events=30`):** `29` folds (`16` `IN_MAIN` `2011–2026`, `13` `IN_SME` `2014–2026`) — reference comparison only.
- **`C_NSE_NATIVE`, `D_BSE_NATIVE`, `E_VERIFIED_CONSOLIDATED_EXCHANGE`, `F_SUBSCRIPTION_TRAJECTORY`, `G_FUNDAMENTAL_MARKET_CONTEXT`:** `0` chronological folds (`UNAVAILABLE` / `INSUFFICIENT_SOURCE_EVIDENCE`).
