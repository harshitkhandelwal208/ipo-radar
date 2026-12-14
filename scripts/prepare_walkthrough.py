#!/usr/bin/env python3
"""Prepare isolated, synthetic CLI/GUI walkthrough stores; never fetch live data."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import tempfile
from zoneinfo import ZoneInfo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New directory only; default: a fresh temporary directory')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if args.output:
        destination = args.output.expanduser().absolute()
        try:
            destination.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error(f"output already exists; choose a new directory: {destination}")
    else:
        destination = Path(tempfile.mkdtemp(prefix='ipo-walkthrough-'))
    destination.chmod(0o700)
    root = destination / 'root'
    cfg = destination / 'config'
    (root / 'data/processed').mkdir(parents=True)
    (cfg / 'live-cache').mkdir(parents=True)
    os.environ['IPO_RADAR_ROOT'] = str(root)
    os.environ['IPO_RADAR_CONFIG'] = str(cfg)
    sys.path.insert(0, str(repo / 'src'))
    import pandas as pd
    from ipo_radar.live import merge, snapshots
    from ipo_radar.schema import LiveIPO, Sourced
    from ipo_radar.cli.workflows import historical_peers

    now = datetime.now(timezone.utc)
    today = now.astimezone(ZoneInfo('Asia/Kolkata')).date()
    targets = [LiveIPO(
        f'DEMO{n}', 'IN_MAIN', f'SYNTHETIC Walkthrough {n}', symbol=f'DEMO{n}',
        status='open', open_date=today - timedelta(days=1), close_date=today + timedelta(days=5),
        listing_date=today + timedelta(days=10), issue_size_m=size,
        sub_by_day={1: {'sub_total': 2.0}}, sub_by_day_source='synthetic completed day1 fixture',
        sources=['nse'], warnings=['SYNTHETIC WALKTHROUGH ONLY; no live source was queried.'],
    ) for n, size in ((19, 100), (20, 1000))]
    rows = []
    for n, size in ((19, 100), (20, 1000)):
        for i in range(n):
            rows.append(dict(ipo_id=f'SYNTHETIC-PEER-{n}-{i}', company=f'SYNTHETIC peer {n}/{i}',
                             market='IN_MAIN', issue_size_m=size,
                             listing_date=today - timedelta(days=60),
                             list_open_gain_pct=float(i - 10), sub_total_d1=2.0))
        rows.append(dict(ipo_id=f'SYNTHETIC-FUTURE-{n}', company='SYNTHETIC future exclusion',
                         market='IN_MAIN', issue_size_m=size,
                         listing_date=today + timedelta(days=30),
                         list_open_gain_pct=999.0, sub_total_d1=2.0))
    history = pd.DataFrame(rows)
    history.to_parquet(root / 'data/processed/ipos.audited-v2.parquet', index=False)
    for target in targets:
        for offset, total, retail in ((48, 1., .5), (24, 1.5, .75), (2, 2., 1.)):
            stamp = now - timedelta(hours=offset)
            target.sub = {key: Sourced(value, 'nse', stamp, 'SYNTHETIC', unit='x')
                          for key, value in (('sub_total', total), ('sub_retail', retail))}
            snapshots.record([target], day=stamp.astimezone(ZoneInfo('Asia/Kolkata')).date(),
                             taken_at=stamp, db_path=cfg / 'state.sqlite', fetch_id=f'synthetic-{offset}')
        # Unknown QIB is deliberately absent from the append-only numeric history.
        target.sub['sub_qib'] = Sourced(None, 'nse', now, 'SYNTHETIC missing category', unit='x')
        snapshots.record_coverage([dict(ipo_id=target.ipo_id, session_date=today - timedelta(days=1),
            session_ist='trading_day', status='partial', source='synthetic',
            reason='SYNTHETIC unobserved interval; missing QIB is unknown, not zero', recorded_at=now)],
            db_path=cfg / 'state.sqlite')
    (cfg / 'live-cache/merged.json').write_text(merge.to_json(targets, fetched_at=now))
    expected = {target.symbol: historical_peers(target, history, now) for target in targets}
    assert expected['DEMO19']['count'] == 19 and expected['DEMO19']['distribution'] is None
    assert expected['DEMO20']['count'] == 20 and expected['DEMO20']['negative_count'] == 10
    assert expected['DEMO20']['subscription_percentile'] == 100
    assert all(value['stage'] == 'day1' for value in expected.values())
    (destination / 'facilitator-answer-key.json').write_text(json.dumps(expected, indent=2))
    with (destination / 'score-sheet.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['participant_id', 'client', 'task', 'unaided_success', 'duration_seconds',
                         'exact_confusion_or_feedback', 'follow_up_fix'])
        writer.writerows([f'P{p}', client, task, '', '', '', '']
                         for p in range(1, 6) for client in ('CLI', 'GUI') for task in range(1, 6))
    runner = destination / 'offline_cli.py'
    runner.write_text('''import os, pathlib, socket, sys
# Guard before importing the application: even an accidental refresh cannot connect.
def blocked(*args, **kwargs):
    raise OSError("SYNTHETIC walkthrough: network disabled")
socket.socket.connect = blocked
socket.socket.connect_ex = blocked
socket.create_connection = blocked
if len(sys.argv) < 2 or sys.argv[1] not in {"live", "show", "timeline", "history", "doctor"}:
    raise SystemExit("Walkthrough permits only live/show/timeline/history/doctor; refresh and writes disabled")
# Keep the synthetic cache reusable without changing its disclosed fetched_at.
pathlib.Path(os.environ["IPO_RADAR_CONFIG"], "live-cache", "merged.json").touch()
from ipo_radar.cli.app import app
app()
''')
    bin_dir = destination / 'bin'
    bin_dir.mkdir()
    wrapper = bin_dir / 'ipo'
    env = {'IPO_RADAR_ROOT': str(root), 'IPO_RADAR_CONFIG': str(cfg),
           'PYTHONPATH': str(repo / 'src')}
    wrapper.write_text('#!/bin/sh\n' + ''.join(f'export {key}={shlex.quote(value)}\n' for key, value in env.items())
                       + f'exec {shlex.quote(sys.executable)} {shlex.quote(str(runner))} "$@"\n')
    wrapper.chmod(0o700)
    # The GUI snapshot location is relative to its server, so copy into isolation.
    shutil.copytree(repo / 'gui', destination / 'gui',
                    ignore=shutil.ignore_patterns('node_modules', '.cache', '.git'))
    modules = repo / 'gui/node_modules'
    if modules.exists():
        (destination / 'gui/node_modules').symlink_to(modules, target_is_directory=True)
    env['IPO_BIN'] = str(wrapper)
    (destination / 'environment.sh').write_text(''.join(
        f'export {key}={shlex.quote(value)}\n' for key, value in env.items()))
    print(json.dumps({'synthetic_only': True, 'directory': str(destination), 'network_calls': 0,
                      'cli': str(wrapper), 'gui': str(destination / 'gui'),
                      'scores': str(destination / 'score-sheet.csv'),
                      'participants_observed': 0}, indent=2))


if __name__ == '__main__':
    main()
