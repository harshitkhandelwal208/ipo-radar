# TASK 09B — CPU exploratory structural baseline research

Exploratory verdict: **no demonstrated incremental predictive value; no tuning, model selection, deployment or promotion**. Genuine original Task 09A run `e3fd1f7b1594` was read locally, with no network calls and no changes to input artifacts. Rolling median is numerically strongest on pooled MAE, but its paired temporal interval includes no improvement. Direction classifiers largely predict no loss and fail to recover losses.

## Reproduce and artifacts

```bash
.venv/bin/python scripts/research_task09b.py --output /tmp/task09b-new
```

The output directory must not exist. Completed outputs are `/tmp/task09b-final` (0700; files 0600): predictions, pooled/segment metrics, fold metrics, reliability bins, paired uncertainty, selection/missingness tables and hash manifest. These are private local scratch outputs, not committed row-level data or trained models. Original manifest SHA256 is pinned to `4a3f8dcfa6c74f0d8f1d777ac685c441fecd520a5c15869102354ab4667f3f44`; all input checksums are checked before use and again after completion. Other runs deliberately fail this positional-mapping safeguard.

## Population and selection bias

The 3,569 labels are **global clean row-level open outcomes**, not an India training population: 4,933 global rows → 2,787 India rows (2,193 clean India row labels) → 2,742 unique reconciled India events (45 duplicate rows collapsed) → 1,147 eligible unique structural events, with 946 positive and 201 negative returns. This is a sequence of different populations and units, not a simple 2,422-row deletion from a common cohort. `B` has 2,148 unique eligible events but is a post-hoc benchmark, outside this experiment. 68 source-ready missing outcomes are not training labels. Ambiguous identities, invalid/quarantined labels, unavailable issue size/lot/context or decision cutoffs and anomalies restrict A eligibility; reasons overlap and must not be summed as mutually exclusive losses.

Eligibility selects 527/1,002 MAIN events (52.6%) and 620/1,740 SME events (35.6%). Eligible median gain is 10.00% MAIN and 9.19% SME, versus 4.00%/5.11% among excluded events with clean labels. Eligible MAIN loss rate is 21.4%, SME 14.2%. Excluded MAIN only has 81 observed outcomes among 475 events, SME 950/1,120, so excluded outcome summaries are themselves selected. Retention depends strongly on historical coverage and market: annual counts and missingness are saved separately. Market return features have 0% missingness in eligible events versus 73.9% excluded; issue size/lot 0% eligible versus 6.2%/23.2% excluded. In eligible events, fresh issue is 37.4% missing, OFS 87.6%, price bands 67.7%, VIX 1.2%. Conclusions cannot generalize to excluded IPOs, all India IPOs or global labels; absent historical zeros further limit direction interpretation.

## Causality and actual split audit

24 supplied market-specific yearly folds are used exactly, with 30 minimum training events. Their test sets contain **1,030 unique events** (477 MAIN, 553 SME); 117 eligible events are initial/unscored history. Every test ID appears once per model/ablation. Training/test IDs are disjoint; reuse of past outcomes in later expanding folds is intentional. Training requires both event cutoff and outcome availability **strictly before** the fold's first test cutoff; 0 supplied training rows failed this independent filter. Models remain frozen for the complete test year. MAIN and SME are trained separately, so market identity is not a predictor. Calendar year and IDs are metadata only.

The original `labels.parquet` has **0 canonical ID matches**: `OutcomeLabel.to_dict()` overwrote the materializer row ID with legacy IDs. It must not be joined on canonical ID. This script binds to the pinned original artifact hashes, verifies identical row counts and rowwise cutoff/window/target/status, plus canonical agreement between dataset/features/eligibility and unique event IDs, then uses the proven co-materialization row order for outcome timestamps. This follows the single shared sorted loop in `materialize.py`. Failure of any check aborts. No original 09A artifact is repaired or rewritten here.

Archival structural timestamps remain unverified: causal outcome splitting does not establish original historical feature publication times. The original 09A archival caveat persists; these are research results, not validated production point-in-time performance.

## Fixed CPU experiment

Only the registry's 14 raw features are allowed. Ablations: market context (six), size/lot (two), combined (eight), +fresh/OFS (ten), +bands (14), +fold-fitted missing indicators. No subscription, fundamentals, GMP, market ID, dates, outcome aliases or post-listing data enter predictors. Median imputation (empty columns retained as zeros) and standardization fit on each training fold only. Missing indicators derive solely from registry fields; no external predictors. Historical baseline uses expanding market-specific training median and loss prevalence; rolling baseline uses last 100 available training outcomes.

Ridge(alpha=10), ElasticNet(alpha=.1,l1_ratio=.5), regularized logistic (C=.1; L2 with Ridge, L1 with ElasticNet), ExtraTrees/RandomForest (40 trees, leaf minimum8), HistGradientBoosting (40 iterations, seven leaves, no early stopping), LightGBM (40 trees/seven leaves), CatBoost (40 iterations/depth3) and XGBoost (40 trees/depth3/hist) all run CPU with one thread. Seed9 where stochastic defaults are explicitly seeded. Vendor defaults otherwise apply; versions are recorded in the manifest. No validation optimization, early-stopping holdout, tuning, threshold search, probability recalibration or feature selection. Classifiers model **loss** (`gain<0`) and use fixed 0.5 cutoff. Regression is gain in percentage points. All candidate comparisons are exploratory multiple comparisons.

## Observed results

Pooled full registry + missing indicators, with baseline comparisons (MAE/RMSE in percentage points):

| model | mae | rmse | balanced_accuracy | mcc | loss_recall | brier | ece_10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| catboost | 28.4474 | 46.9896 | 0.5056 | 0.0527 | 0.016 | 0.1524 | 0.0313 |
| elastic_logistic | 29.1305 | 48.5434 | 0.5027 | 0.066 | 0.0053 | 0.1509 | 0.055 |
| extra_trees | 27.6067 | 45.9353 | 0.5 | 0.0 | 0.0 | 0.1501 | 0.0404 |
| hist_gradient | 28.0468 | 46.8557 | 0.4966 | -0.0128 | 0.0372 | 0.1692 | 0.0905 |
| historical | 27.1555 | 48.6351 | 0.5 | 0.0 | 0.0 | 0.1496 | 0.0089 |
| lightgbm | 28.3439 | 47.0365 | 0.5049 | 0.0195 | 0.0479 | 0.1686 | 0.1072 |
| random_forest | 27.9941 | 46.3546 | 0.5 | 0.0 | 0.0 | 0.1532 | 0.0522 |
| ridge_logistic | 29.2162 | 48.6737 | 0.505 | 0.0441 | 0.016 | 0.1553 | 0.0626 |
| rolling100 | 26.1615 | 45.1711 | 0.5 | 0.0 | 0.0 | 0.1491 | 0.0166 |
| xgboost | 29.1061 | 47.8881 | 0.5016 | 0.0053 | 0.0638 | 0.1771 | 0.1243 |

Segment results for full registry + indicators and baselines (all other model/segment metrics remain in the output CSV):

| model | segment | mae | rmse | balanced_accuracy | mcc | loss_recall | brier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| catboost | IN_MAIN | 23.2739 | 33.4227 | 0.5097 | 0.073 | 0.0275 | 0.1818 |
| catboost | IN_SME | 32.9099 | 56.1162 | 0.4989 | -0.0174 | 0.0 | 0.1269 |
| elastic_logistic | IN_MAIN | 23.8273 | 35.65 | 0.5046 | 0.0842 | 0.0092 | 0.1788 |
| elastic_logistic | IN_SME | 33.7049 | 57.383 | 0.5 | 0.0 | 0.0 | 0.1268 |
| extra_trees | IN_MAIN | 22.2942 | 31.9954 | 0.5 | 0.0 | 0.0 | 0.1807 |
| extra_trees | IN_SME | 32.1891 | 55.2005 | 0.5 | 0.0 | 0.0 | 0.1237 |
| hist_gradient | IN_MAIN | 22.8083 | 32.5287 | 0.4871 | -0.0469 | 0.0367 | 0.204 |
| hist_gradient | IN_SME | 32.5654 | 56.3603 | 0.5042 | 0.0171 | 0.038 | 0.1392 |
| historical | IN_MAIN | 20.417 | 32.8875 | 0.5 | 0.0 | 0.0 | 0.1792 |
| historical | IN_SME | 32.9679 | 58.9299 | 0.5 | 0.0 | 0.0 | 0.124 |
| lightgbm | IN_MAIN | 23.1069 | 32.8573 | 0.5036 | 0.0128 | 0.0642 | 0.2062 |
| lightgbm | IN_SME | 32.8611 | 56.4762 | 0.5011 | 0.0049 | 0.0253 | 0.1362 |
| random_forest | IN_MAIN | 22.8842 | 32.6705 | 0.5 | 0.0 | 0.0 | 0.1834 |
| random_forest | IN_SME | 32.4018 | 55.5115 | 0.5 | 0.0 | 0.0 | 0.1272 |
| ridge_logistic | IN_MAIN | 23.7575 | 35.4584 | 0.5083 | 0.0581 | 0.0275 | 0.187 |
| ridge_logistic | IN_SME | 33.9248 | 57.6902 | 0.4989 | -0.0174 | 0.0 | 0.1279 |
| rolling100 | IN_MAIN | 20.692 | 32.2475 | 0.5 | 0.0 | 0.0 | 0.1801 |
| rolling100 | IN_SME | 30.8794 | 53.8837 | 0.5 | 0.0 | 0.0 | 0.1224 |
| xgboost | IN_MAIN | 23.6148 | 33.795 | 0.5014 | 0.0045 | 0.0734 | 0.213 |
| xgboost | IN_SME | 33.8427 | 57.3257 | 0.4989 | -0.0033 | 0.0506 | 0.1461 |

All ablations, pooled MAE / Brier for every fixed candidate:

| model | ablation | mae | brier |
| --- | --- | --- | --- |
| catboost | bands | 28.8589 | 0.1496 |
| catboost | bands_missing | 28.4474 | 0.1524 |
| catboost | combined | 28.0138 | 0.1508 |
| catboost | fresh_ofs | 28.0832 | 0.15 |
| catboost | market | 28.16 | 0.1508 |
| catboost | size_lot | 27.3627 | 0.1504 |
| elastic_logistic | bands | 27.5871 | 0.1505 |
| elastic_logistic | bands_missing | 29.1305 | 0.1509 |
| elastic_logistic | combined | 27.206 | 0.1507 |
| elastic_logistic | fresh_ofs | 27.3548 | 0.1507 |
| elastic_logistic | market | 26.9738 | 0.1505 |
| elastic_logistic | size_lot | 26.5891 | 0.1504 |
| extra_trees | bands | 26.9132 | 0.1497 |
| extra_trees | bands_missing | 27.6067 | 0.1501 |
| extra_trees | combined | 26.9187 | 0.1499 |
| extra_trees | fresh_ofs | 26.9837 | 0.1503 |
| extra_trees | market | 27.1235 | 0.1501 |
| extra_trees | size_lot | 26.4579 | 0.1499 |
| hist_gradient | bands | 27.9289 | 0.1692 |
| hist_gradient | bands_missing | 28.0468 | 0.1692 |
| hist_gradient | combined | 27.8782 | 0.1689 |
| hist_gradient | fresh_ofs | 27.8763 | 0.1684 |
| hist_gradient | market | 27.7216 | 0.1687 |
| hist_gradient | size_lot | 27.0554 | 0.1591 |
| historical | none | 27.1555 | 0.1496 |
| lightgbm | bands | 27.8922 | 0.1683 |
| lightgbm | bands_missing | 28.3439 | 0.1686 |
| lightgbm | combined | 27.6338 | 0.1671 |
| lightgbm | fresh_ofs | 27.715 | 0.1668 |
| lightgbm | market | 27.6485 | 0.1644 |
| lightgbm | size_lot | 26.9132 | 0.1581 |
| random_forest | bands | 27.3838 | 0.1555 |
| random_forest | bands_missing | 27.9941 | 0.1532 |
| random_forest | combined | 27.2215 | 0.1555 |
| random_forest | fresh_ofs | 27.1971 | 0.1554 |
| random_forest | market | 27.3993 | 0.1563 |
| random_forest | size_lot | 27.0294 | 0.1539 |
| ridge_logistic | bands | 27.4929 | 0.1553 |
| ridge_logistic | bands_missing | 29.2162 | 0.1553 |
| ridge_logistic | combined | 27.111 | 0.153 |
| ridge_logistic | fresh_ofs | 27.2774 | 0.1542 |
| ridge_logistic | market | 26.8758 | 0.1517 |
| ridge_logistic | size_lot | 26.5951 | 0.1509 |
| rolling100 | none | 26.1615 | 0.1491 |
| xgboost | bands | 28.7313 | 0.1763 |
| xgboost | bands_missing | 29.1061 | 0.1771 |
| xgboost | combined | 28.4447 | 0.1781 |
| xgboost | fresh_ofs | 28.3846 | 0.1782 |
| xgboost | market | 28.7054 | 0.1769 |
| xgboost | size_lot | 28.8658 | 0.1753 |

Pooled OOS loss prevalence is 18.25% (MAIN22.85%, SME14.29%). Historical prevalence has ECE0.0089, rolling0.0166; full ML0.0313–0.1243. ECE uses ten fixed-width probability bins; reliability CSV reports bin counts, mean prediction and observed losses by model/ablation/segment. Low Brier or near-50% balanced accuracy with zero loss recall is weak direction performance. No probabilities are calibrated using test labels.

Paired temporal uncertainty: 1,000 bootstrap samples of **calendar-year clusters**, sampling both markets together to retain common shocks; same events paired to historical baseline. 16 years, exploratory percentile95% intervals, no IID row bootstrap or fold duplication. A negative delta favors the candidate. These intervals describe observed year variation and are not corrected for multiple comparisons; small early folds and structural shifts limit them.

| model | metric | delta | lo | hi |
| --- | --- | --- | --- | --- |
| catboost | dmae | 1.2919 | -1.1738 | 4.4813 |
| catboost | dbrier | 0.0028 | -0.0028 | 0.0073 |
| elastic_logistic | dmae | 1.975 | -0.8793 | 5.326 |
| elastic_logistic | dbrier | 0.0013 | -0.0034 | 0.0043 |
| extra_trees | dmae | 0.4512 | -1.4215 | 3.5078 |
| extra_trees | dbrier | 0.0005 | -0.002 | 0.003 |
| hist_gradient | dmae | 0.8913 | -1.356 | 3.9806 |
| hist_gradient | dbrier | 0.0196 | 0.0122 | 0.0272 |
| historical | dmae | 0.0 | 0.0 | 0.0 |
| historical | dbrier | 0.0 | 0.0 | 0.0 |
| lightgbm | dmae | 1.1884 | -0.8765 | 4.3189 |
| lightgbm | dbrier | 0.019 | 0.0118 | 0.0283 |
| random_forest | dmae | 0.8386 | -1.3971 | 4.6127 |
| random_forest | dbrier | 0.0037 | -0.0003 | 0.0066 |
| ridge_logistic | dmae | 2.0607 | -0.9064 | 5.4339 |
| ridge_logistic | dbrier | 0.0057 | 0.0004 | 0.0129 |
| rolling100 | dmae | -0.994 | -2.8733 | 1.1168 |
| rolling100 | dbrier | -0.0005 | -0.0012 | 0.0003 |
| xgboost | dmae | 1.9506 | 0.0495 | 4.8352 |
| xgboost | dbrier | 0.0275 | 0.0176 | 0.0432 |

Rolling100 MAE delta is −0.994pp [−2.873, 1.117]; Brier delta −0.00048 [−0.00122, 0.00032]. Neither establishes a stable gain. Full ML MAE intervals generally straddle zero; some probability models are clearly worse. Fresh/OFS and bands add no stable demonstrated improvement. Additional historical coverage and verified source timestamps are more justified than promotion or tuning.

Completed runtime: 38.26s. Installed optional packages: {'lightgbm': '4.7.0', 'catboost': '1.2.10', 'xgboost': '3.4.1'}. Inputs remained byte-identical. No models persisted; promotion decision `none`.
