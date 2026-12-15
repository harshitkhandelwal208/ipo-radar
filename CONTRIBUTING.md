# Contributing

Thanks for helping improve IPO Radar. The project is local-first and Python 3.12+. The optional GUI source workflow requires Node.js 22.12+. The Python package is the supported offline demo; forecasts remain disabled pending prospective evidence.

## Set up and run offline

From the repository root:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/ipo research demo --json
.venv/bin/python -m pytest -q
```

The demo uses synthetic records, temporary storage and no network. Install dependencies before disconnecting: package installation may need internet, but the demo and tests should run offline afterward. On Windows, use `.venv\Scripts\python.exe` and `.venv\Scripts\ipo.exe` in place of `.venv/bin/...`.

The GUI is optional and needed only when working on GUI source. From `gui/`, with Node 22.12+:

```sh
npm ci
npm run build
npm run dev
```

For a GUI/API change, run the focused Python test and relevant GUI checks. Avoid live provider collection in tests; use synthetic fixtures, temporary directories and mocked HTTP. Do not use personal caches or stores as test inputs.

## Changes and review

Keep changes focused and explain the user-visible behavior. Add a regression test for behavior changes. For model or data work, include source provenance, cutoff/availability assumptions and leakage checks; synthetic tests do not establish forecast quality. Never include credentials, personal paths, raw provider responses, restricted datasets, logs, trained weights or private Git history. Check the applicable license before proposing a source or fixture.

Before opening a PR:

```sh
.venv/bin/python -m pytest -q
 git diff --check
```

If you changed GUI source, also run `(cd gui && npm run build)`. Report commands and results, including unavailable platform checks. Do not claim a Windows result without a Windows run. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/LICENSING_MATRIX.md](docs/LICENSING_MATRIX.md), and [docs/BEGINNER_ISSUES.md](docs/BEGINNER_ISSUES.md).

## Full checkout versus Python export

Contributor commands above target the full development checkout, which includes tests and optional GUI source. The clean Python export/wheel intentionally omits tests and GUI files; it includes an installed synthetic offline demo (`ipo research demo --json`) but does not provide the full-repository test suite. The GUI requires Node only when building or running its source.
