# Architecture

IPO Radar is a local-first Python package with a command-line interface and optional JavaScript GUI. It does not require a hosted service for its offline demo. Forecast outputs are disabled: the current research report and model card do not establish a qualified prospective cohort.

```mermaid
flowchart TD
  CLI[Python CLI] --> S[Python services]
  GUI[Optional GUI source] --> API[Local Node adapter]
  API --> S
  S --> D[Local SQLite and cache]
  S --> L[Local exports and reports]
  S -. explicit authorized collection only .-> P[External source providers]
  X[Synthetic offline demo] --> S
  S -. forecast serving disabled .-> F[Forecasts]
```

## Responsibilities

- `src/ipo_radar/cli/` exposes command behavior. Shared analysis and orchestration live in Python modules so CLI and GUI can use the same rules.
- `src/ipo_radar/live/` owns local snapshot, observation, outcome and research-ledger storage. Read-only commands should not collect data or send alerts implicitly.
- `src/ipo_radar/data/` contains data parsing and transformations. Provider/data rights and availability must be tracked separately from code licensing.
- `gui/server/` is an optional local adapter; `gui/src/` is the browser interface. Node.js 22.12+ is only required to build/run GUI source.
- `models/` and research artifacts may contain private or restricted material. They are not part of the clean Python export.

## Data and trust boundaries

The installed Python package and synthetic demo can run offline after dependencies are installed. Provider collection is a separate, explicit operation and depends on permitted access. Imported files, provider responses, databases and serialized model artifacts are untrusted inputs. Do not load arbitrary weights or publish raw observations without a rights review. Forecasts, probabilities and intervals remain unavailable until prospective qualification is independently met. See [docs/LOCAL_WORKFLOWS.md](LOCAL_WORKFLOWS.md), [docs/MODEL_CARD.md](MODEL_CARD.md), and [docs/LICENSING_MATRIX.md](LICENSING_MATRIX.md).

The release wheel is Python-only and omits the test suite and GUI source. The full development checkout is needed for contributor test commands; install Node.js 22.12+ only if building or running GUI source. See [docs/RELEASE_REHEARSAL.md](RELEASE_REHEARSAL.md).
