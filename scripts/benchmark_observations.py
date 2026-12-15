#!/usr/bin/env python3
"""Bounded-memory, offline benchmark of the independent observation ledger.

Run: .venv/bin/python scripts/benchmark_observations.py
Only synthetic fixtures in a disposable temporary directory are written. The
script prints JSON; it does not open the user's configured observation database.
"""
from __future__ import annotations

import argparse
import json
import platform
import sqlite3
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter

from ipo_radar.live import observation_store as store
from ipo_radar.model.process_metrics import peak_rss_mb

NOW = datetime(2026, 12, 14, 7, tzinfo=timezone.utc)
BASE = NOW - timedelta(days=30)


def fixture(index: int) -> dict:
    return {
        "ipo_id": f"IN_MAIN:BENCH{index % 100:03d}", "provider_ipo_id": f"BENCH{index % 100:03d}",
        "stable_identity": {"verified": True, "synthetic": True},
        "category": "sub_total", "value": float(index % 1000) / 100,
        "source_time": BASE + timedelta(seconds=index),
        "semantic_scope": "nse_single_exchange", "exchange": "NSE", "segment": "IN_MAIN",
        "acquisition_mode": "injected_provider", "parser_version": "benchmark-v1",
        "denominator_scope": "synthetic_nse_book", "anchor_scope": "unknown",
        "payload": {"synthetic": True},
    }


def timed(operation):
    start = perf_counter()
    result = operation()
    return result, perf_counter() - start


def write(db: Path, fetch: str, rows: list[dict]):
    return store.record_provider_cycle(
        provider="nse", fetch_id=fetch, observed_at=NOW, rows=rows, db_path=db,
        coverage_details={"acquisition_mode": "injected_provider"},
    )


def footprint(db: Path) -> dict:
    return {"database_bytes": db.stat().st_size,
            "sidecar_bytes": sum(p.stat().st_size for p in db.parent.glob(db.name + "-*") if p.is_file())}


def benchmark(sizes: list[int], batch_size: int, single_count: int) -> dict:
    report = {
        "synthetic_only": True, "temporary_storage_only": True,
        "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
        "batch_size": batch_size, "single_write_sample_count": single_count,
        "fixture_ipos": 100, "milestones": [],
    }
    with tempfile.TemporaryDirectory(prefix="ipo-observations-benchmark-") as temporary:
        db = Path(temporary) / "synthetic-observations.sqlite"
        # Initialize imports/read machinery before timing so cold module imports
        # do not dominate the first query measurement.
        store.status(db_path=db)
        cursor = 0
        single_seconds = []
        for index in range(min(single_count, sizes[0])):
            _, seconds = timed(lambda index=index: write(db, f"single-{index}", [fixture(index)]))
            single_seconds.append(seconds)
            cursor += 1
        report["single_write_seconds"] = {
            "total": sum(single_seconds), "mean": sum(single_seconds) / len(single_seconds),
            "min": min(single_seconds), "max": max(single_seconds),
        }
        _, cold_read_seconds = timed(lambda: store.history(db_path=db, provider="nse", ipo_id="IN_MAIN:BENCH000"))
        report["cold_read_seconds"] = cold_read_seconds
        cumulative_write_seconds = sum(single_seconds)
        for target in sizes:
            stage_start = cursor
            stage_seconds = 0.0
            while cursor < target:
                stop = min(cursor + batch_size, target)
                batch = [fixture(i) for i in range(cursor, stop)]
                _, elapsed = timed(lambda: write(db, f"batch-{cursor}-{stop}", batch))
                stage_seconds += elapsed
                cursor = stop
            cumulative_write_seconds += stage_seconds
            duplicate_rows = [fixture(i) for i in range(max(0, target - batch_size), target)]
            duplicate, duplicate_seconds = timed(lambda: write(db, f"duplicate-{target}", duplicate_rows))
            history, history_seconds = timed(lambda: store.history(db_path=db, provider="nse", ipo_id="IN_MAIN:BENCH000"))
            coverage, coverage_seconds = timed(lambda: store.coverage(db_path=db, provider="nse"))
            status, status_seconds = timed(lambda: store.status(db_path=db))
            integrity, verify_seconds = timed(lambda: store.verify(db_path=db))
            with sqlite3.connect(db) as conn:
                query_plans = {
                    "provider_and_ipo_history": [row[3] for row in conn.execute(
                        f"EXPLAIN QUERY PLAN SELECT record_json FROM {store.TABLE} WHERE provider=? AND ipo_id=? ORDER BY observed_at_utc,rowid",
                        ("nse", "IN_MAIN:BENCH000"))],
                    "ipo_only_history": [row[3] for row in conn.execute(
                        f"EXPLAIN QUERY PLAN SELECT record_json FROM {store.TABLE} WHERE ipo_id=? ORDER BY observed_at_utc,rowid",
                        ("IN_MAIN:BENCH000",))],
                    "provider_coverage": [row[3] for row in conn.execute(
                        f"EXPLAIN QUERY PLAN SELECT record_json FROM {store.COVERAGE_TABLE} WHERE provider=? ORDER BY observed_at_utc,rowid",
                        ("nse",))],
                }
            report["milestones"].append({
                "rows": target, "new_batch_rows": target - stage_start,
                "batch_write_seconds": stage_seconds, "cumulative_write_seconds": cumulative_write_seconds,
                "batch_rows_per_second": (target - stage_start) / stage_seconds,
                "duplicate_rows": duplicate["coverage"]["duplicate_rows"], "duplicate_seconds": duplicate_seconds,
                "provider_ipo_history_rows": len(history), "provider_ipo_history_seconds": history_seconds,
                "coverage_rows": len(coverage), "coverage_seconds": coverage_seconds,
                "status_seconds": status_seconds, "status_row_count": status["row_count"],
                "verify_seconds": verify_seconds, "verified": integrity["verified"],
                **footprint(db), "query_plans": query_plans,
                "process_peak_rss_kib": peak_rss_mb() * 1024,
            })
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="10000,100000", help="ascending row milestones")
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--single-count", type=int, default=20)
    args = parser.parse_args()
    sizes = [int(part) for part in args.sizes.split(",")]
    if sizes != sorted(set(sizes)) or min(sizes) < 1 or args.batch_size < 1 or args.single_count < 1:
        parser.error("sizes must be positive, unique and ascending; sample/batch sizes must be positive")
    print(json.dumps(benchmark(sizes, args.batch_size, args.single_count), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
