# Local release candidate review

| Check | Decision |
| --- | --- |
| Private training reproducibility | Pass. Two local runs agreed on serialized weights, membership and reload probes. |
| Forecast qualification | Blocked. No qualified prospective cohort. Keep weights and forecast outputs out of distribution. |
| Original Git history | Exclude. The review found 73 tracked paths in models/, including uploaded Parquet files, joblib weights and a training log. Historical documentation and model reports include personal filesystem paths. |
| Fixture rights | Exclude. Third-party CSV and HTML fixtures require individual review. |
| Secret review | Partial. A pattern scan of 395 historical text blobs across 12 commits found home paths and token-like statistics keys. It did not establish absence of credentials in binaries or all uncommitted material. |
| Linux wheel and offline demo | See rehearsal record for the exact build tested. |
| Windows execution | Passed RC2 wheel installation, demo and synthetic training on Windows. |
| Five-person walkthrough | Pending genuine user feedback. |
| Stable release | Pending final artifact, licensing, privacy and usability review. |

Recheck hashes after any edit. Do not ship a source checkout, raw notebooks, provider responses, private configuration, logs, trained weights or Git metadata.
