# Final Candidate Selection & Readiness Report (Task 07D)

Generated `2026-12-13T11:08:38Z` | Commit `5ee4fa1ab4e7` (`src_sha256=b055c37ab4a34968`, `git_dirty=True`) | Dataset `cf5d68dc` (`task04.1-v2`) | Schema `2026.06-v2` / Group `2026.07b-v1`.

> [!NOTE]
> All candidate configurations (`LightGBM` for `IN_MAIN`, `CatBoost` + causal `B2` fallback for `IN_SME`) retain the conservative untuned parameters validated in Task 07C across `F6_live_compatible` features and `5` seeds (`7, 8, 9, 10, 11`). Listing years `2022–2026*` remain previously inspected retrospective development data. Production `models/bundle.joblib` was not modified and CLI/GUI forecasts remain disabled.

## 1. Reproducible Command & Frozen Environment

- **Exact rerun command:** `.venv/bin/python -m ipo_radar.model.benchmark_07d`
- **Hardware:** `Linux-7.3.8-300.fc45.x86_64-x86_64-with-glibc2.44` (`12` CPUs, `cpu_only=True`, `thread_cap=2`)
- **Research bundle artifact directory (private local store):** `~/.config/ipo-radar/experiments/task07d/research_bundle`
- **Total end-to-end runtime:** `2936.11s`

## 2. Final Stage-by-Stage Candidate Leaderboard (`2022–2026*`, `5`-Seed Primary vs Baselines)

| Scope | Stage | Candidate | n | Cov% | MAE | Ref MAE | Rel Imp% | MedAE | RMSE | Worst 10% | MAE - Ref (95% CI) | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | pre_open | lgbm | 341 | 100.0% | 21.12 | 20.42 | -3.4% | 14.85 | 30.78 | 73.9 | +0.70 [-0.47, +1.83] | 1.0000 |
| IN_MAIN | day1 | lgbm | 341 | 100.0% | 19.78 | 20.42 | +3.1% | 13.53 | 29.15 | 69.2 | -0.64 [-2.42, +0.84] | 0.6272 |
| IN_MAIN | day2 | lgbm | 341 | 100.0% | 19.35 | 20.42 | +5.2% | 13.48 | 28.75 | 68.3 | -1.06 [-2.87, +0.40] | 0.2729 |
| IN_MAIN | close | lgbm | 341 | 100.0% | 15.89 | 20.41 | +22.2% | 10.77 | 24.11 | 56.5 | -4.52 [-6.39, -2.78] | 0.0030 |
| IN_MAIN | pre_listing (reused close) | lgbm | 341 | 100.0% | 15.89 | 20.41 | +22.2% | 10.77 | 24.11 | 56.5 | -4.52 [-6.39, -2.78] | 0.0030 |
| IN_SME | pre_open | catboost | 386 | 100.0% | 37.79 | 39.66 | +4.7% | 22.56 | 59.59 | 143.8 | -1.87 [-4.31, +0.49] | 0.3658 |
| IN_SME | day1 | catboost | 386 | 100.0% | 35.30 | 39.68 | +11.0% | 22.95 | 56.87 | 135.4 | -4.37 [-7.14, -1.52] | 0.0030 |
| IN_SME | day2 | catboost | 386 | 100.0% | 34.29 | 39.20 | +12.5% | 22.26 | 55.74 | 132.6 | -4.90 [-7.48, -2.10] | 0.0030 |
| IN_SME | close | catboost | 386 | 100.0% | 32.84 | 38.35 | +14.4% | 20.10 | 54.69 | 131.7 | -5.52 [-8.21, -2.43] | 0.0030 |
| IN_SME | pre_listing (reused close) | catboost | 386 | 100.0% | 32.84 | 38.35 | +14.4% | 20.10 | 54.69 | 131.7 | -5.52 [-8.21, -2.43] | 0.0030 |

## 3. Five-Seed `IN_SME` Target Scale & Missing-Subscription `B2` Fallback Verification (`close`)

| Policy | n | Direct ML% | Fallback% | MAE | RMSE | Bias | MAE - B2 (95% CI) | MAE - Pure ML (95% CI) | Sub Present MAE | Sub Missing MAE | 5-Seed Std |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Direct CatBoost 5-seed mean (no fallback) | 386 | 100.0% | 0.0% | 32.84 | 54.69 | -13.35 | -5.52 [-8.21, -2.43] | +0.00 [+0.00, +0.00] | 23.52 | 52.51 | n/a |
| Direct CatBoost 5-seed + B2 sub fallback | 386 | 67.9% | 32.1% | 31.51 | 51.95 | -8.24 | -6.85 [-8.85, -4.81] | -1.33 [-3.30, +0.43] | 23.52 | 48.37 | 0.231 |
| z_log CatBoost 5-seed mean (no fallback) | 386 | 100.0% | 0.0% | 33.05 | 55.35 | -15.18 | -5.31 [-7.97, -2.24] | +0.21 [-0.20, +0.63] | 23.66 | 52.88 | n/a |
| z_log CatBoost 5-seed + B2 sub fallback | 386 | 67.9% | 32.1% | 31.60 | 52.38 | -9.57 | -6.76 [-8.70, -4.79] | -1.24 [-3.25, +0.52] | 23.66 | 48.37 | n/a |
| Always B2 rolling-10 baseline | 386 | 0.0% | 100.0% | 38.35 | 58.95 | -10.97 | +0.00 [+0.00, +0.00] | +5.52 [+2.43, +8.21] | 33.61 | 48.37 | n/a |

## 4. Candidate Research Bundle Stress Testing & Compute Latency

- **Stress cases verified (`13/13` scenarios):** `13 / 13` passed with zero `NaN`/`inf` outputs and zero unintended network calls.
- **Single-IPO inference latency (research bundle, 5-seed ensemble):** mean `78.29 ms`, p95 `104.36 ms`.
- **Process peak RSS during bundle validation & stress run:** `2316.9 MB`.

## 5. Task 08 Readiness Decision

- **Status:** **READY FOR TASK 08 PROSPECTIVE PREDICTION VALIDATION (Research Shadow Only).**
- **Prospective validation candidates:** `IN_MAIN` `close` (and explicit `pre_listing` reuse) with untuned `LightGBM`; `IN_SME` `close` (and `day1`/`day2` subject to missing-subscription fallback) with untuned `CatBoost` + `B2` fallback.
- **Deferred to historical baseline only:** `IN_MAIN` `pre_open` (`B1` historical median), plus any cell failing independent interval or probability qualification gates (see [`MODEL_POLICY.md`](MODEL_POLICY.md)).
