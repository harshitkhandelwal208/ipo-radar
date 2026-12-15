# Handoff — TASK 09B

**Complete: exploratory CPU research; no promotion.**

- Reproducible runner: [`scripts/research_task09b.py`](../../scripts/research_task09b.py).
- Report: [`docs/TASK_09B.md`](../TASK_09B.md), with population reconciliation, positional label-ID workaround, causal fold audit, complete candidate/ablation MAE and Brier, segment metrics and uncertainty.
- Genuine immutable input: private Task09A `exchange-native-v1-a_structural_baseline-e3fd1f7b1594`; original manifest SHA pinned and all checksums verified before/after.
- Local private outputs: `/tmp/task09b-final` (0700 directory; 0600 artifacts). `manifest.json`, `predictions.csv`, `metrics.csv`, `fold_metrics.csv`, `calibration.csv`, `paired_uncertainty.csv`, `selection.csv`, `selection_year.csv`, `missingness.csv`. Scratch outputs require regeneration if /tmp is cleared.
- 1,147 eligible; 1,030 distinct OOS events over24 exact supplied folds; 117 initial/unscored. No overlap/double-counting, no outcome availability violations, no private input mutations or network calls.
- Historical MAE27.1555, rolling10026.1615; paired rolling delta95% interval [−2.8733,1.1168]pp. No stable predictive gain demonstrated. Full ML loss recall0–6.4%; fixed prevalence competes with every full ML classifier on Brier.
- The original labels file uses legacy IDs. The narrowly hash-bound fallback verifies complete co-materialized row alignment and uses canonical IDs from dataset/features/eligibility. No repaired artifact substituted into this experiment.
- Future action: improve representative historical coverage and verified publication timestamps; keep all results exploratory. No production bundle, protected data, frozen research bundle or promotion pointer changed.
