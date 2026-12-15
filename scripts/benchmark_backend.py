#!/usr/bin/env python3
"""Repeatable offline backend read benchmark for Milestone 2.

Measures 100 cached detail reads against an isolated fixture cache/SQLite store across:
1. Python service layer (`cli.service.build_view` + `match.resolve` + JSON serialization), excluding startup.
2. End-to-end CLI (`ipo show <query> --json`), including process startup.
3. End-to-end local GUI Express bridge (`GET /api/ipos/<query>`), including HTTP + CLI startup.

Does not touch user config, sends no alerts, and blocks outbound HTTP via localhost blackhole proxy env.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
import json
import math
import os
from pathlib import Path
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent


def _percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return math.nan
    ordered = sorted(samples)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = min(len(ordered) - 1, math.ceil(idx))
    if lo == hi:
        return round(ordered[lo], 2)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


def _summarize(samples: list[float]) -> dict[str, float]:
    return {
        "n": len(samples),
        "min_ms": round(min(samples), 2),
        "p50_ms": _percentile(samples, 50.0),
        "mean_ms": round(statistics.fmean(samples), 2),
        "p95_ms": _percentile(samples, 95.0),
        "max_ms": round(max(samples), 2),
    }


def _seed_fixture(cfg_dir: Path) -> str:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from ipo_radar import config
    from ipo_radar.alerts.engine import IST
    from ipo_radar.live import merge, snapshots
    from ipo_radar.schema import LiveIPO, Sourced

    config.CONFIG_FILE = cfg_dir / "config.toml"
    config.STATE_DB = cfg_dir / "state.sqlite"
    config.LIVE_CACHE = cfg_dir / "live-cache"
    config.LIVE_CACHE.mkdir(parents=True, exist_ok=True)

    now = datetime.now(IST)
    today = now.date()
    issues = [
        LiveIPO(
            ipo_id="tonbo imaging",
            market="IN_MAIN",
            company="Tonbo Imaging India Limited",
            symbol="TONBO",
            status="open",
            open_date=today,
            close_date=today + timedelta(days=2),
            listing_date=today + timedelta(days=6),
            price_low=665.0,
            price_high=700.0,
            lot_size=21,
            issue_size_m=8520.0,
            fresh_issue_pct=0.0,
            sub={
                "sub_qib": Sourced(0.4, "nse", now, unit="x"),
                "sub_nii": Sourced(1.2, "nse", now, unit="x"),
                "sub_retail": Sourced(0.9, "nse", now, unit="x"),
                "sub_total": Sourced(0.8, "nse", now, unit="x"),
            },
            sub_by_day={1: {"sub_total": 0.4, "sub_retail": 0.5}},
            sources=["nse", "chittorgarh"],
            provenance={"market": "nse", "sub.sub_total": "nse"},
        ),
        LiveIPO(
            ipo_id="zetwerk",
            market="IN_MAIN",
            company="Zetwerk Manufacturing Businesses Limited",
            symbol="ZETWERK",
            status="upcoming",
            open_date=today + timedelta(days=2),
            close_date=today + timedelta(days=4),
            price_low=143.0,
            price_high=151.0,
            lot_size=99,
            issue_size_m=50120.0,
            fresh_issue_pct=56.0,
            sources=["chittorgarh"],
            provenance={"market": "chittorgarh"},
        ),
    ]
    merge._write_cache(issues, fetched_at=now)
    snapshots.record(issues, day=today, taken_at=now, fetch_id="bench-seed")
    return "TONBO"


def _bench_service(cfg_dir: Path, query: str, reads: int) -> dict[str, float]:
    from ipo_radar import config
    from ipo_radar.cli import match, service
    from ipo_radar.cli.analysis import to_jsonable
    from ipo_radar.redact import redact_mapping

    config.CONFIG_FILE = cfg_dir / "config.toml"
    config.STATE_DB = cfg_dir / "state.sqlite"
    config.LIVE_CACHE = cfg_dir / "live-cache"

    # Warm one import/read before sampling steady-state cached service reads
    _ = service.build_view(refresh=False)

    times_ms: list[float] = []
    for _ in range(reads):
        t0 = time.perf_counter()
        view = service.build_view(refresh=False)
        res = match.resolve(query, view.live.ipos)
        assert res.match is not None
        analysis = next(a for a in view.analyses if a.ipo_id == res.match.ipo_id)
        payload = json.dumps(redact_mapping(to_jsonable(analysis)), ensure_ascii=False)
        assert '"ipo_id"' in payload
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return _summarize(times_ms)


def _bench_cli(ipo_bin: Path, env: dict[str, str], query: str, reads: int) -> dict[str, float]:
    times_ms: list[float] = []
    for i in range(reads):
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(ipo_bin), "show", query, "--json"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert '"ipo_id"' in proc.stdout
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        if (i + 1) % 25 == 0:
            print(f"[cli] {i + 1}/{reads}", file=sys.stderr, flush=True)
    return _summarize(times_ms)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _bench_gui(ipo_bin: Path, env: dict[str, str], query: str, reads: int) -> dict[str, float]:
    node_bin = shutil.which("node")
    if node_bin is None:
        return {"error": "node not installed"}  # type: ignore[dict-item]
    port = _free_port()
    srv_env = {**env, "PORT": str(port), "IPO_BIN": str(ipo_bin), "IPO_RADAR_ROOT": str(REPO_ROOT)}
    proc = subprocess.Popen(
        [node_bin, "server/index.mjs"],
        cwd=REPO_ROOT / "gui",
        env=srv_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 10.0
        ready = False
        while time.monotonic() < deadline:
            try:
                resp = httpx.get(f"{base_url}/api/meta", timeout=1.0, trust_env=False)
                if resp.status_code == 200:
                    ready = True
                    break
            except httpx.HTTPError:
                time.sleep(0.05)
        if not ready:
            raise RuntimeError("GUI server did not become ready in time")

        times_ms: list[float] = []
        with httpx.Client(trust_env=False, timeout=30.0) as client:
            for i in range(reads):
                t0 = time.perf_counter()
                resp = client.get(f"{base_url}/api/ipos/{query}")
                assert resp.status_code == 200, resp.text
                assert resp.json()["symbol"] == query
                times_ms.append((time.perf_counter() - t0) * 1000.0)
                if (i + 1) % 25 == 0:
                    print(f"[gui] {i + 1}/{reads}", file=sys.stderr, flush=True)
        return _summarize(times_ms)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def _machine_info() -> dict[str, str | int]:
    cpu = platform.processor() or "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    node_ver = "missing"
    if shutil.which("node"):
        node_ver = subprocess.run(["node", "--version"], capture_output=True, text=True, check=False).stdout.strip()
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu": cpu,
        "cpu_count": os.cpu_count() or 0,
        "python": platform.python_version(),
        "node": node_ver,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark 100 cached detail reads across service, CLI, and GUI.")
    parser.add_argument("--reads", type=int, default=100, help="Number of cached reads per tier (default 100).")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    ipo_bin = REPO_ROOT / ".venv" / "bin" / "ipo"
    if not ipo_bin.exists():
        raise SystemExit(f"missing {ipo_bin}")

    with tempfile.TemporaryDirectory(prefix="ipo-bench-") as tmp:
        tmp_path = Path(tmp)
        cfg_dir = tmp_path / "cfg"
        query = _seed_fixture(cfg_dir)
        cache_file = cfg_dir / "live-cache" / "merged.json"
        env = {
            **os.environ,
            "IPO_RADAR_CONFIG": str(cfg_dir),
            "IPO_RADAR_ROOT": str(REPO_ROOT),
            "NO_COLOR": "1",
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        env.pop("TERM", None)

        service_stats = _bench_service(cfg_dir, query, args.reads)
        print(f"[service] done p95={service_stats['p95_ms']}ms", file=sys.stderr, flush=True)
        os.utime(cache_file, None)
        cli_stats = _bench_cli(ipo_bin, env, query, args.reads)
        print(f"[cli] done p95={cli_stats['p95_ms']}ms", file=sys.stderr, flush=True)
        os.utime(cache_file, None)
        gui_stats = _bench_gui(ipo_bin, env, query, args.reads)

    report = {
        "recorded_at_utc": datetime.now(tz=None).astimezone().isoformat(),
        "reads_per_tier": args.reads,
        "target_service_p95_ms": 500.0,
        "machine": _machine_info(),
        "service_detail_cached": service_stats,
        "cli_show_end_to_end": cli_stats,
        "gui_detail_end_to_end": gui_stats,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
