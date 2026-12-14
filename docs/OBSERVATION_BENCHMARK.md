# Independent observation-store benchmark

Measured on 2026-12-14 against the final Task 08G.3 implementation, using Python 3.12.16 and SQLite 3.54.1. These are local synthetic measurements, not live-provider throughput or a production SLA. Other verification work was running concurrently, so timings are indicative single samples.

Reproduce from the repository root:

```bash
.venv/bin/python scripts/benchmark_observations.py
```

The script writes only a disposable `TemporaryDirectory` database, explicitly passes its path to every store operation, makes no network requests, and deletes its fixtures afterward. It never opens configured user storage. It retains at most 1,000 input rows per write batch; status uses the store's SQL aggregates. No storage implementation was changed for this benchmark.

The fixture distributes unique source observations across 100 synthetic mainboard IPOs, one provider, one category and the `injected_provider` acquisition mode. Every row includes identity, provenance and a small payload. The same database grows from 10k to 100k unique rows; 20 initial single-row transactions precede 1,000-row batches. Each milestone then retries 1,000 existing observations under a new fetch ID: all deduplicate, while one new coverage cycle is recorded. Integrity verification passed at both milestones.

| Measurement | 10,000 rows | 100,000 rows |
|---|---:|---:|
| Cumulative successful insert time | 0.633 s | 7.463 s |
| New batched rows at this stage | 9,980 | 90,000 |
| Batched insertion time for this stage | 0.622 s | 6.831 s |
| Batched rows / second | 16,034 | 13,176 |
| Retry 1,000 duplicate observations | 30.78 ms | 28.41 ms |
| Provider + IPO history lookup | 1.38 ms / 100 rows | 9.84 ms / 1,000 rows |
| Provider coverage lookup | 0.40 ms / 31 cycles | 0.98 ms / 122 cycles |
| SQL status aggregation | 63.50 ms | 1,174.01 ms |
| Integrity verification | 0.197 s | 2.174 s |
| SQLite database size | 23,113,728 bytes | 231,206,912 bytes |
| Sidecars after completed writes | 0 bytes | 0 bytes |
| Process peak RSS | 215,628 KiB | 221,260 KiB |

The 20 single-row transactions averaged **0.514 ms** each (minimum 0.370 ms, maximum 2.573 ms), including initial schema creation in the first transaction. Their combined time was 10.28 ms. The first read incurred **0.973 s** of cold module/import initialization, measured separately before the table's warmed lookups. Cumulative insert time excludes fixture construction, duplicate retry measurements and reads. Peak RSS is the process high-water mark including imported dependencies, fixture batches and returned query results; it is not incremental SQLite memory.

## Query plans

`EXPLAIN QUERY PLAN` returned the same plans at both sizes:

| Operation | Access and ordering |
|---|---|
| History with provider + IPO | `SEARCH provider_observations USING INDEX observation_source (provider=? AND ipo_id=?)`; temporary B-tree for output ordering |
| History with IPO alone | `SCAN provider_observations USING INDEX observation_asof`; temporary B-tree for the last ordering term |
| Coverage with provider | `SEARCH provider_observation_cycles USING INDEX sqlite_autoindex_provider_observation_cycles_1 (provider=?)`; temporary B-tree for output ordering |

Provider-filtered IPO history uses an index to narrow candidates. An IPO-only history request still scans the observation index, so its latency should not be inferred from the indexed lookup figures. Status scans and aggregates rows in SQLite and returns provider summaries without constructing all historical JSON records in Python; its work remains proportional to history size. Coverage history returns individual cycles and scales with the number of fetch attempts, including failures and duplicate-only cycles, rather than only unique observations.

## One-million-row feasibility

One million rows were **not executed** in this run to limit disk and memory pressure while the test suite ran concurrently. At this fixture's observed storage density, a linear estimate is **about 2.31 GB** for the database, plus transient rollback-journal space during writes. At the final stage's observed insertion rate, 1M inserts would take roughly **76 seconds** of measured write time, excluding generation, verification, queries and possible larger-database/cache effects. Linear estimates from the 100k checkpoint suggest roughly **12 seconds** for status and **22 seconds** for verification; these estimates are not measured guarantees.

Bounded 1,000-row ingestion batches make a 1M synthetic ingestion run feasible without holding 1M input objects. It can be requested explicitly:

```bash
.venv/bin/python scripts/benchmark_observations.py --sizes 10000,100000,1000000 --batch-size 1000
```

Full unfiltered history and Parquet export currently materialize rows, so bounded ingestion memory does not establish their 1M-row memory safety. Large exports should be filtered by provider/date until streaming export is implemented and measured. An IPO-only index, cached/incremental status counters, and streaming exports remain potential future scaling work; they were not changed here.

## Raw measured output

```json
{
  "batch_size": 1000,
  "cold_read_seconds": 0.973336842000208,
  "fixture_ipos": 100,
  "milestones": [
    {
      "batch_rows_per_second": 16034.027998923973,
      "batch_write_seconds": 0.6224262550040294,
      "coverage_rows": 31,
      "coverage_seconds": 0.0004027310005767504,
      "cumulative_write_seconds": 0.6327045650032233,
      "database_bytes": 23113728,
      "duplicate_rows": 1000,
      "duplicate_seconds": 0.030781694998950115,
      "new_batch_rows": 9980,
      "process_peak_rss_kib": 215628,
      "provider_ipo_history_rows": 100,
      "provider_ipo_history_seconds": 0.0013780049994238652,
      "query_plans": {
        "ipo_only_history": [
          "SCAN provider_observations USING INDEX observation_asof",
          "USE TEMP B-TREE FOR LAST TERM OF ORDER BY"
        ],
        "provider_and_ipo_history": [
          "SEARCH provider_observations USING INDEX observation_source (provider=? AND ipo_id=?)",
          "USE TEMP B-TREE FOR ORDER BY"
        ],
        "provider_coverage": [
          "SEARCH provider_observation_cycles USING INDEX sqlite_autoindex_provider_observation_cycles_1 (provider=?)",
          "USE TEMP B-TREE FOR ORDER BY"
        ]
      },
      "rows": 10000,
      "sidecar_bytes": 0,
      "status_row_count": 10000,
      "status_seconds": 0.06350494999969669,
      "verified": true,
      "verify_seconds": 0.19731223799863074
    },
    {
      "batch_rows_per_second": 13175.951513466845,
      "batch_write_seconds": 6.830626229006157,
      "coverage_rows": 122,
      "coverage_seconds": 0.0009783189998415764,
      "cumulative_write_seconds": 7.46333079400938,
      "database_bytes": 231206912,
      "duplicate_rows": 1000,
      "duplicate_seconds": 0.0284081680001691,
      "new_batch_rows": 90000,
      "process_peak_rss_kib": 221260,
      "provider_ipo_history_rows": 1000,
      "provider_ipo_history_seconds": 0.009835110999119934,
      "query_plans": {
        "ipo_only_history": [
          "SCAN provider_observations USING INDEX observation_asof",
          "USE TEMP B-TREE FOR LAST TERM OF ORDER BY"
        ],
        "provider_and_ipo_history": [
          "SEARCH provider_observations USING INDEX observation_source (provider=? AND ipo_id=?)",
          "USE TEMP B-TREE FOR ORDER BY"
        ],
        "provider_coverage": [
          "SEARCH provider_observation_cycles USING INDEX sqlite_autoindex_provider_observation_cycles_1 (provider=?)",
          "USE TEMP B-TREE FOR ORDER BY"
        ]
      },
      "rows": 100000,
      "sidecar_bytes": 0,
      "status_row_count": 100000,
      "status_seconds": 1.174013500000001,
      "verified": true,
      "verify_seconds": 2.1742507800008752
    }
  ],
  "python": "3.12.16",
  "single_write_sample_count": 20,
  "single_write_seconds": {
    "max": 0.0025729539993335493,
    "mean": 0.000513915499959694,
    "min": 0.0003703599995787954,
    "total": 0.01027830999919388
  },
  "sqlite": "3.54.1",
  "synthetic_only": true,
  "temporary_storage_only": true
}
```
