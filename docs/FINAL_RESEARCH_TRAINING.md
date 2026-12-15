# Final private research training

Completed a final CPU research fit using the original verified 09A structural population and 09B evidence. Promotion remains **none**. No production model, 07d.1 bundle, primary experiment or original input artifact was changed.

```bash
.venv/bin/python scripts/train_research_final.py \
  --as-of 2026-12-14T00:00:00Z \
  --output "$HOME/.config/ipo-radar/experiments/final-research/v1-20261214T000000Z-new"
```

The output must be new and outside the repository. The completed version is `~/.config/ipo-radar/experiments/final-research/v1-20261214T000000Z`; independent reproducibility output is the same path with `-repro` appended. Directories are 0700 and files 0600. The private joblib bundle contains per-segment rolling100 median gain and loss prevalence, historical loss prevalence, and exploratory ExtraTrees size/lot regressor and loss classifier. ExtraTrees uses the fixed 09B settings: 40 trees, minimum leaf8, seed9, one CPU thread, median imputation and scaling fitted only to causal training rows. No optimization, threshold search, calibration or promotion occurs. Rolling100 is the pooled numerical 09B leader, not evidence of stable superiority in each segment.

| Segment | Training events | Losses | Historical loss prevalence | Rolling100 median gain | Rolling100 loss prevalence |
| --- | ---: | ---: | ---: | ---: | ---: |
| IN_MAIN | 527 | 113 | 21.44% | 10.2542% | 26% |
| IN_SME | 620 | 88 | 14.19% | 36.0577% | 13% |

All 1,147 eligible events have decision cutoff and outcome availability strictly before the explicit as-of timestamp; none were excluded by that timestamp. Latest outcome availability is 2026-10-08 for MAIN and 2025-04-30 for SME. These are historical fitted constants, not forecasts or prospective performance estimates.

The script checks pinned 09A manifest and 09B manifest/metrics SHA256 values, all original artifact checksums, and agreement with 09B's recorded inputs. It checks canonical uniqueness and dataset/features/eligibility alignment. Original label IDs are legacy IDs; labels are mapped only through the reviewed pinned co-materialization row order, with exact cutoff/window/target/status agreement. Missing timestamps, unavailable labels, invalid status or targets abort. Source and evidence hashes are checked again after fitting.

The first run completed in 5.07 seconds; a separate repeat completed in 4.82 seconds. Reloaded bundle predictions were exactly equal on all 1,147 training events. Independent repeat bundle, membership CSV and diagnostic predictions were byte-identical. These checks establish serialization/reproducibility only; training-row predictions are not reported as evaluation. Reusing the completed output path failed as intended before writing. Manifest records versions, script/input/output hashes, timestamp, membership counts, limitations and runtime. No network calls are made.

No computational blocker prevented the fit. Scientific blockers remain: archival feature publication timestamps are unverified; eligible events are selected; historical zero outcomes are absent; the challenger is exploratory and 09B did not demonstrate incremental predictive value. There is no new held-out or prospective evaluation from this final fit. More verified point-in-time coverage and prospective independent observations are needed before any promotion decision.
