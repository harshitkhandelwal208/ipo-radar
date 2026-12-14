# NSE observation service

The transient user service started on 14 December 2026 at 16:15 IST. Its first successful cycle added 27 category readings, bringing the ledger to 54 across two cycles. This is observation-only collection. It does not count toward the primary forecast soak.

From the repository root, inspect or stop the service with the following commands.

```bash
systemctl --user status ipo-radar-observations
.venv/bin/ipo research observations scheduler-status --json
.venv/bin/ipo research observations verify --json
systemctl --user stop ipo-radar-observations
```

To start again after a stop or reboot, first confirm the scheduler is idle. Run from the repository root.

```bash
systemd-run --user --unit=ipo-radar-observations --working-directory="$PWD" --property=UMask=0077 --property=Restart=on-failure --property=RestartSec=300 --property=StandardOutput=null --property=StandardError=journal "$PWD/.venv/bin/ipo" research observations run --live --provider nse --poll-interval 300 --json
```

The scheduler waits 300 seconds between checks and polls only in its configured trading window. The user manager supervises the service across terminal closure. Logout may stop it, and reboot removes the transient unit. Sleep or network outages can leave gaps. Inspect coverage after resuming. Stop this collector before running the primary scheduler, which shares the polling lock.
