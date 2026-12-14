# NSE observation service

## Diagnosis and restoration (14 December 2026)

The earlier transient user service started at 16:15 IST, then was stopped normally at 16:49:54 IST after 34 minutes 33 seconds. The journal contains no collector crash for that run. At diagnosis, the transient unit no longer existed, the observation lock was free, and its PID 271006 metadata was stale. A transient unit does not survive reboot; the journal crosses a boot boundary before the restoration. The record does not identify who requested the earlier stop.

A persistent user unit was installed at `~/.config/systemd/user/ipo-radar-observations.service`, enabled for `default.target`, and started at 22:06:54 IST. Verification showed `active/running`, `enabled`, and a single service PID 16903 matching the held observation lock metadata with provider `nse`. The primary runtime polling lock was free before restoration. The ledger verified successfully with 209 readings before and after startup. No outside-session collection was forced; the service started after the polling window and waits for an eligible session. A successful next-session poll has not yet been observed.

This is NSE-only observation collection (`MODE_C_OBSERVATION_ONLY`), at a 300-second check cadence. The application polls only on configured trading days between 09:00 inclusive and 17:00 exclusive Asia/Kolkata; checks outside that window skip collection. Each collection also acquires the shared primary polling lock. It generates no forecasts and does not count toward the primary forecast soak. The primary scheduler remains unstarted.

## Install or reinstall

Run from the repository root with an existing `.venv/bin/ipo`. These commands assume the repository path contains no quotes, backslashes, or systemd `%` specifiers (the current path meets this requirement). Check both schedulers first; do not install/start over an independently running collector or primary scheduler. Stale lock metadata alone does not mean a process is running: inspect `lock_held`.

```bash
.venv/bin/ipo research observations scheduler-status --json
.venv/bin/ipo research scheduler status --json
mkdir -p "$HOME/.config/systemd/user"
cat > "$HOME/.config/systemd/user/ipo-radar-observations.service" <<UNIT
[Unit]
Description=IPO Radar NSE observation-only collector

[Service]
Type=simple
WorkingDirectory=$PWD
ExecStart="$PWD/.venv/bin/ipo" research observations run --live --provider nse --poll-interval 300 --json
UMask=0077
Restart=on-failure
RestartSec=300
TimeoutStopSec=90
StandardOutput=null
StandardError=journal

[Install]
WantedBy=default.target
UNIT
chmod 600 "$HOME/.config/systemd/user/ipo-radar-observations.service"
systemd-analyze --user verify "$HOME/.config/systemd/user/ipo-radar-observations.service"
systemctl --user daemon-reload
systemctl --user enable --now ipo-radar-observations.service
```

If a previous managed service is active and its unit has changed, use `systemctl --user restart ipo-radar-observations.service` after reloading. Do not launch a second foreground collector or `systemd-run` transient unit.

## Inspect, stop, and uninstall

```bash
systemctl --user status ipo-radar-observations.service --no-pager
systemctl --user is-enabled ipo-radar-observations.service
systemctl --user show ipo-radar-observations.service -p MainPID -p ExecStart -p FragmentPath
.venv/bin/ipo research observations scheduler-status --json
.venv/bin/ipo research observations verify --json
journalctl --user -u ipo-radar-observations.service -n 30 --no-pager
```

The application lock PID should match systemd's `MainPID`, with `provider: nse`, `running: true`, and `lock_held: true`. This lock excludes another observation loop; do not delete its persistent lock file. Provider health shows the last actual poll, so it may remain old overnight. Standard output is discarded while stderr is journaled; the observation ledger is the collection record.

To stop now while retaining next-login startup:

```bash
systemctl --user stop ipo-radar-observations.service
.venv/bin/ipo research observations scheduler-status --json
```

To stop and disable next-login startup:

```bash
systemctl --user disable --now ipo-radar-observations.service
```

To uninstall the unit, run the disable command above, then:

```bash
rm "$HOME/.config/systemd/user/ipo-radar-observations.service"
systemctl --user daemon-reload
systemctl --user reset-failed
```

The persistent unit survives reboot and starts when the user manager starts on login. No linger setting was changed; logout may stop the user manager. Terminal closure alone does not stop it. Sleep, logout, and network outages can leave gaps; inspect coverage after resuming. Stop and disable this collector before starting the primary scheduler, which shares the polling lock. The observation ledger is retained when the unit is removed.
