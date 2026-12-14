"""Exercise portable commands with POSIX-only modules genuinely unavailable."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_demo_without_posix_modules_or_network(tmp_path):
    script = '''
import builtins, socket
original_import = builtins.__import__
def portable_import(name, *args, **kwargs):
    if name in {"resource", "fcntl"}:
        raise ModuleNotFoundError(name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = portable_import
def deny_network(*args, **kwargs):
    raise AssertionError("demo attempted network access")
socket.create_connection = deny_network
socket.socket.connect = deny_network
from typer.testing import CliRunner
from ipo_radar.cli.app import app
for args in (["research", "demo", "--json"], ["research", "outcomes", "demo", "all", "--json"]):
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, (result.output, repr(result.exception))
from ipo_radar.live.observation_scheduler import run_scheduler, scheduler_status
from pathlib import Path
root = Path("unused-scheduler")
assert not scheduler_status(config_dir=root)["running"]
try:
    run_scheduler(live=True, config_dir=root)
except RuntimeError as exc:
    assert "POSIX flock" in str(exc)
else:
    raise AssertionError("scheduler ran without process locking")
assert not root.exists()
from ipo_radar.model.process_metrics import peak_rss_mb
try:
    peak_rss_mb()
except RuntimeError as exc:
    assert "POSIX resource" in str(exc)
else:
    raise AssertionError("benchmark invented unavailable RSS")
'''
    env = {**os.environ, "IPO_RADAR_CONFIG": str(tmp_path / "config")}
    # Preserve the source import path when running outside the checkout.
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    result = subprocess.run([sys.executable, "-c", script], cwd=tmp_path,
                            env=env, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("platform,rss,expected", [("linux", 2048, 2.0), ("darwin", 2097152, 2.0)])
def test_peak_rss_units(monkeypatch, platform, rss, expected):
    from types import SimpleNamespace
    from ipo_radar.model import process_metrics
    monkeypatch.setitem(sys.modules, "resource", SimpleNamespace(
        RUSAGE_SELF=0, getrusage=lambda _: SimpleNamespace(ru_maxrss=rss)))
    monkeypatch.setattr(process_metrics.sys, "platform", platform)
    assert process_metrics.peak_rss_mb() == expected
