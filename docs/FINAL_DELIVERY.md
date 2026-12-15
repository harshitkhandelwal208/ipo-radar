# Training and release delivery

## Completed evidence

| Task | Delivery |
| --- | --- |
| 09A | Versioned candidate datasets, coverage and integrity reports |
| 09B | CPU chronological benchmarks, 24 folds and 1,030 held-out IPOs |
| 09C | Genuine NSE capture, official filing downloads and recovery queue |
| 09D | Observation service setup, CPU financial extraction and SME priorities |
| 09E | Eight prospectus downloads, reviewed statements and measured zero eligibility increase |
| Final fit | Private reproducible fit on 1,147 IPOs with reload parity |
| Local workflows | CLI and GUI timelines and historical peer gating |
| Release packaging | Reviewed Python source archive, wheel and isolated Linux demo |

The completed Linux rehearsal is in the local user data directory under `ipo-radar/release-rehearsals/20261214-final2`. Its source archive SHA-256 is `e760d1648f020995f9011892585fdfceb4806d512579b996e2459ff0b32a2a67`. Its wheel SHA-256 is `dde366961f0f1eb2316e1a8e9055df9635f2812c7046cb9fd3fee73bd32c7553`.

## Remaining release evidence

Windows execution and five real user walkthroughs remain pending. The source distribution omits the GUI, tests, private datasets and trained weights. This package cannot be presented as the full development repository or a qualified forecasting product.

See [NSE service operations](TASK_09D_NSE.md) for current installation and runtime checks. Genuine prospective model validation and primary operational soak remain incomplete. Earlier work cannot substitute for elapsed collection time and reconciled outcomes.

The final fit completed in about five seconds on CPU. Kaggle GPU is unnecessary for this dataset, these models and packaging. Evaluate remote GPU only if a measured future workload exceeds local memory or acceptable runtime and the inputs are permitted for upload.

The [first prerelease](https://github.com/darshan-200710/ipo-radar/releases/tag/v0.2.0-rc.1) is public. The hashes above describe an earlier local rehearsal. Use the checksums attached to each GitHub release for downloads.
