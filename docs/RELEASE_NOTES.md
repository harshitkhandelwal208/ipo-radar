# Release notes — 0.2.0rc1

**Status — prerelease candidate.** This release provides local research and historical analytics. Windows execution and user walkthroughs remain pending. Model forecasts remain unqualified.

## Highlights

- Local Python CLI and reusable Python analysis with an optional GUI source workflow.
- Offline synthetic demos and temporary-store workflows for exercising package mechanics without private datasets.
- Local observation timelines disclose reading age, source and missing coverage; historical peer comparisons are shown separately from forecasts and require at least 20 matches for distributions.
- Clean Python export rehearsal is defined with a source manifest, wheel install and offline smoke phase.

## Limitations and release gates

- Forecasts, probabilities and prediction intervals are disabled and unavailable pending prospective qualification. Historical research results are not a forecast endorsement.
- Demo records are synthetic and verify behavior only. They do not establish model skill, market performance or user feedback.
- Redistribution rights for historical data, provider observations, prospectus material and weights are not assumed. The release export excludes uncertain artifacts and Git history; licensing and privacy review remain required.
- Linux/Windows clean-install status, real five-person walkthrough and final artifact review must be checked against the current [release checklist](RELEASE_CHECKLIST.md). Windows execution and actual walkthrough feedback are pending where no evidence is recorded.

## Migration notes

The clean export is a Python wheel and source manifest, not a migration of the development checkout. It contains no private databases, data, caches, research outputs or trained weights. Existing local stores should be backed up before upgrading; no automatic schema migration or cross-version store compatibility is promised by this draft. GUI source is optional and requires Node.js 22.12+; Python-only demo and wheel use require Python 3.12+.

## Python-only export

The reviewed export is Python-only: it omits the test suite, GUI source, GUI build output, private data, and model weights. After installing dependencies, its offline synthetic demo is `ipo research demo --json`; it also runs a small synthetic Ridge mechanics example during release rehearsal. Contributor test commands require the full development checkout. Building the optional GUI requires Node.js 22.12+ and GUI source, neither is included in the wheel.
