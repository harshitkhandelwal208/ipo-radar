# Clean release rehearsal

Run from the repository with Python 3.12 and build prerequisites installed:

```sh
.venv/bin/python -m pip install setuptools wheel
.venv/bin/python scripts/rehearse_release.py --output /tmp/ipo-release-rehearsal-unique
```

On Windows use `.venv\Scripts\python.exe` and a new directory outside the checkout.
The output directory must not exist. No publish or tag operation is performed.

`scripts/rehearse_release.py` copies an explicit allowlist of root licensing files,
selected release guides, the rehearsal script/workflow and `src/ipo_radar/**/*.py`.
It emits `source-manifest.json` with a SHA-256 for every copied file. No `.git`
history, data, model weights, tests/fixtures, Kaggle uploads, logs, GUI artifacts,
private configuration or historical research reports are exported. The development
README is omitted; the reviewed release notes are copied to the export README. Source code
and copied license files still require the release licensing review; export is not
permission to redistribute third-party material.

The wheel is built from that exported source; every member must be Python package
source or wheel metadata. A new venv installs the wheel and dependencies, then runs
from an empty directory outside the checkout with a fresh HOME/config/cache.
Dependency installation can use the network. The synthetic smoke phase blocks
socket connections and uses dead proxies. The package's installed `ipo research
demo --json` command must emit valid JSON. A deterministic, entirely synthetic
Ridge example trains on 24 rows, checks six held-out predictions and saves no
weights. This is an install/training mechanics check, not IPO forecast evidence.

The output contains `result.json`, `demo.json`, `toy-training.json`,
`source-manifest.json`, `source-export.zip`, the clean source, wheel and disposable venv.
Build artifacts are confined to a separate `build-source` directory. These remain
private local artifacts and are not uploaded by CI. `clean-wheel.yml` defines the
same fresh-install check on Linux and Windows, Python 3.12. Windows execution is
pending CI; a Linux run cannot establish Windows compatibility.

## Observed execution, 2026-12-14

The initial `/tmp/ipo-release-rehearsal-20261214-a` attempt failed before building:
the repository venv lacked `setuptools.build_meta`. Installing `setuptools` and
`wheel` with the command above resolved that prerequisite. Rehearsal B (`/tmp/ipo-release-rehearsal-20261214-b`) passed all Linux checks
with 125 exported files. Its toy held-out MSE was `6.730479904381413e-07`.
A final run below includes the completed release guides and clean source archive.
