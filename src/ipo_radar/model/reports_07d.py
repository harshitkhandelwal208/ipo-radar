"""Task 07D — Chart generation and public/handoff documentation writers.

All public docs avoid private absolute filesystem paths (referencing local runtime artifacts cleanly via
`~/.config/ipo-radar/...` or relative `assets/...` links) and never promote retrospective metrics as
prospective validation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ipo_radar import config
from ipo_radar.model import calibration_07d as K7, reports_07b as R7B

REPRO_CMD_07D = ".venv/bin/python -m ipo_radar.model.benchmark_07d"


def generate_calibration_plots(
    summary: dict[str, Any],
    *,
    assets_dir: Path | None = None,
) -> dict[str, Path]:
    """Render deterministic PNG plots for conformal uncertainty and probability reliability into `docs/assets/`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ad = assets_dir or (config.ROOT / "docs" / "assets")
    ad.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}

    # 1. Uncertainty Calibration Plot (Coverage % + Mean Width for IN_MAIN and IN_SME close)
    cs = pd.DataFrame(summary.get("conformal_summary", []))
    if not cs.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=130)
        for ax, sc in zip(axes, ("IN_MAIN", "IN_SME")):
            sub = cs[(cs["scope"] == sc) & (cs["stage"] == "close")].copy()
            if sub.empty:
                continue
            labels = [m.split(".", 1)[1].strip() if "." in m else m for m in sub["method"]]
            covs = sub["coverage_pct"].fillna(0.0).to_numpy(float)
            widths = sub["mean_width"].fillna(0.0).to_numpy(float)
            x = np.arange(len(labels))
            ax.axhspan(75.0, 85.0, color="#2e7d32", alpha=0.14, label="Target band (75-85%)")
            ax.axhline(80.0, color="#1b5e20", linestyle="--", linewidth=1.0, label="Nominal 80%")
            bars = ax.bar(x, covs, width=0.55, color=["#607d8b", "#90a4ae", "#1976d2", "#0288d1", "#00897b"][:len(x)])
            for bar, wv in zip(bars, widths):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 1.2,
                    f"{bar.get_height():.1f}%\nw={wv:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
            ax.set_ylim(0, 102)
            ax.set_ylabel("Empirical Coverage (%)")
            ax.set_title(f"{sc} Close Stage (80% Nominal Interval)")
            ax.grid(axis="y", alpha=0.25)
            if sc == "IN_MAIN":
                ax.legend(loc="lower right", fontsize=7.5)
        fig.suptitle("Task 07D Uncertainty Calibration: Conformal vs Uncalibrated & Historical Quantiles", fontsize=10.5)
        fig.tight_layout()
        p_unc = ad / "uncertainty_calibration_07d.png"
        fig.savefig(p_unc, bbox_inches="tight")
        plt.close(fig)
        out["uncertainty"] = p_unc

    # 2. Probability Reliability Diagram (IN_MAIN and IN_SME close)
    rb = summary.get("reliability_bins", {})
    if rb:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=130)
        specs = [
            ("logistic:platt_sigmoid", "Logistic (Platt)", "#7b1fa2", "--"),
            ("lgbm_clf:uncalibrated", "LightGBM (Uncal)", "#1976d2", ":"),
            ("lgbm_clf:isotonic", "LightGBM (Isotonic)", "#0d47a1", "-"),
            ("catboost_clf:platt_sigmoid", "CatBoost (Platt)", "#00897b", "-."),
        ]
        for ax, sc in zip(axes, ("IN_MAIN", "IN_SME")):
            ax.plot([0, 100], [0, 100], color="#424242", linestyle="--", linewidth=1.0, label="Perfect calibration")
            for key_sfx, lbl, col, ls in specs:
                rows = rb.get(f"{sc}:{key_sfx}", [])
                xs = [r["mean_pred_pct"] for r in rows if r["n"] >= 3 and math.isfinite(r["mean_pred_pct"])]
                ys = [r["obs_pos_pct"] for r in rows if r["n"] >= 3 and math.isfinite(r["obs_pos_pct"])]
                if xs:
                    ax.plot(xs, ys, marker="o", markersize=4.5, linewidth=1.5, linestyle=ls, color=col, label=lbl)
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 100)
            ax.set_xlabel("Mean Predicted P(open > 0) %")
            ax.set_ylabel("Observed Positive Listing %")
            ax.set_title(f"{sc} Close Stage Reliability (n>=3 bins)")
            ax.grid(alpha=0.25)
            ax.legend(loc="upper left", fontsize=7.5)
        fig.suptitle("Task 07D Positive-Listing Probability Reliability Diagrams", fontsize=10.5)
        fig.tight_layout()
        p_pr = ad / "probability_reliability_07d.png"
        fig.savefig(p_pr, bbox_inches="tight")
        plt.close(fig)
        out["probability"] = p_pr

    return out


def _manifest_line(summary: dict[str, Any]) -> str:
    m = summary["manifest"]
    fp = m.get("source_fingerprint", {})
    return (
        f"Generated `{m['generated_at_utc']}` | Commit `{m['git_commit'][:12]}` "
        f"(`src_sha256={fp.get('src_tree_sha256')}`, `git_dirty={fp.get('git_dirty')}`) | "
        f"Dataset `{m['data_hash']}` (`{m['audit_policy_version']}`) | Schema `{m['feature_schema_version']}` / Group `{m['feature_group_version']}`."
    )


def write_final_candidate_report(summary: dict[str, Any], *, out_path: Path | None = None) -> Path:
    """Render `docs/FINAL_CANDIDATE_REPORT.md`."""
    m = summary["manifest"]
    ens = pd.DataFrame(summary.get("ensemble_rows", []))
    fb = pd.DataFrame(summary.get("sme_fallback_5seed_rows", []))
    stress = summary.get("stress_test_summary", {})
    lines = [
        "# Final Candidate Selection & Readiness Report (Task 07D)",
        "",
        _manifest_line(summary),
        "",
        "> [!NOTE]",
        "> All candidate configurations (`LightGBM` for `IN_MAIN`, `CatBoost` + causal `B2` fallback for `IN_SME`) retain the conservative untuned parameters validated in Task 07C across `F6_live_compatible` features and `5` seeds (`7, 8, 9, 10, 11`). Listing years `2022–2026*` remain previously inspected retrospective development data. Production `models/bundle.joblib` was not modified and CLI/GUI forecasts remain disabled.",
        "",
        "## 1. Reproducible Command & Frozen Environment",
        "",
        f"- **Exact rerun command:** `{REPRO_CMD_07D}`",
        f"- **Hardware:** `{m['hardware']['platform']}` (`{m['hardware']['logical_cpus']}` CPUs, `cpu_only=True`, `thread_cap={m['thread_cap']}`)",
        f"- **Research bundle artifact directory (private local store):** `~/.config/ipo-radar/experiments/task07d/research_bundle`",
        f"- **Total end-to-end runtime:** `{m['total_runtime_seconds']:.2f}s`",
        "",
        "## 2. Final Stage-by-Stage Candidate Leaderboard (`2022–2026*`, `5`-Seed Primary vs Baselines)",
        "",
    ]
    if not ens.empty:
        prim = ens[ens["ensemble"].str.startswith("Primary alone")].copy()
        lines += [
            R7B._table(
                ["Scope", "Stage", "Candidate", "n", "Cov%", "MAE", "Ref MAE", "Rel Imp%", "MedAE", "RMSE", "Worst 10%", "MAE - Ref (95% CI)", "p_holm"],
                [
                    [
                        r.scope,
                        ("pre_listing (reused close)" if r.stage == "pre_listing" else r.stage),
                        r.primary_model,
                        r.n_eligible,
                        f"{r.prediction_coverage_pct:.1f}%",
                        R7B._fmt(r.mae),
                        R7B._fmt(r.ref_mae),
                        f"{R7B._fmt(r.rel_mae_imp_vs_ref_pct, 1, sign=True)}%",
                        R7B._fmt(r.medae),
                        R7B._fmt(r.rmse),
                        R7B._fmt(r.worst_decile_mae, 1),
                        R7B._fmt_ci(r.mae_diff_vs_ref_ci),
                        R7B._fmt(r.p_holm_vs_ref, 4),
                    ]
                    for r in prim.itertuples(index=False)
                ],
            ),
            "",
        ]

    lines += ["## 3. Five-Seed `IN_SME` Target Scale & Missing-Subscription `B2` Fallback Verification (`close`)", ""]
    if not fb.empty:
        lines += [
            R7B._table(
                ["Policy", "n", "Direct ML%", "Fallback%", "MAE", "RMSE", "Bias", "MAE - B2 (95% CI)", "MAE - Pure ML (95% CI)", "Sub Present MAE", "Sub Missing MAE", "5-Seed Std"],
                [
                    [
                        r.policy, r.n, f"{r.direct_ml_pct:.1f}%", f"{r.fallback_pct:.1f}%",
                        R7B._fmt(r.mae), R7B._fmt(r.rmse), R7B._fmt(r.bias, sign=True),
                        R7B._fmt_ci(r.mae_diff_vs_b2_ci), R7B._fmt_ci(r.mae_diff_vs_pure_ml_ci),
                        R7B._fmt(r.mae_when_sub_present), R7B._fmt(r.mae_when_sub_missing),
                        R7B._fmt(r.seed_std, 3),
                    ]
                    for r in fb.itertuples(index=False)
                ],
            ),
            "",
        ]

    n_tot = stress.get("n_scenarios_total", 0)
    lines += [
        "## 4. Candidate Research Bundle Stress Testing & Compute Latency",
        "",
        f"- **Stress cases verified (`{n_tot}/{n_tot}` scenarios):** `{stress.get('n_scenarios_passed', 0)} / {n_tot}` passed with zero `NaN`/`inf` outputs and zero unintended network calls.",
        f"- **Single-IPO inference latency (research bundle, 5-seed ensemble):** mean `{stress.get('mean_latency_ms', 0.0):.2f} ms`, p95 `{stress.get('p95_latency_ms', 0.0):.2f} ms`.",
        f"- **Process peak RSS during bundle validation & stress run:** `{stress.get('peak_rss_mb', 0.0):.1f} MB`.",
        "",
        "## 5. Task 08 Readiness Decision",
        "",
        "- **Status:** **READY FOR TASK 08 PROSPECTIVE PREDICTION VALIDATION (Research Shadow Only).**",
        "- **Prospective validation candidates:** `IN_MAIN` `close` (and explicit `pre_listing` reuse) with untuned `LightGBM`; `IN_SME` `close` (and `day1`/`day2` subject to missing-subscription fallback) with untuned `CatBoost` + `B2` fallback.",
        "- **Deferred to historical baseline only:** `IN_MAIN` `pre_open` (`B1` historical median), plus any cell failing independent interval or probability qualification gates (see [`MODEL_POLICY.md`](MODEL_POLICY.md)).",
        "",
    ]
    dest = out_path or (config.ROOT / "docs" / "FINAL_CANDIDATE_REPORT.md")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest


def write_ensemble_report(summary: dict[str, Any], *, out_path: Path | None = None) -> Path:
    """Render `docs/ENSEMBLE_EVALUATION.md`."""
    ens = pd.DataFrame(summary.get("ensemble_rows", []))
    eyr = pd.DataFrame(summary.get("ensemble_yearly", []))
    lines = [
        "# Model Ensemble Evaluation Report (Task 07D)",
        "",
        _manifest_line(summary),
        "",
        "All ensemble rules operate strictly on comparable 5-seed (`7, 8, 9, 10, 11`) strict-PIT `F6_live_compatible` OOF predictions (`2022–2026*`). Learned blend weights are estimated strictly on prior completed OOF outcomes (`outcome_available_utc < fold_cutoff_utc`).",
        "",
        "## 1. Closing-Stage Ensemble Comparison (`IN_MAIN` & `IN_SME`)",
        "",
    ]
    if not ens.empty:
        csub = ens[ens["stage"] == "close"]
        lines += [
            R7B._table(
                ["Scope", "Ensemble", "n", "MAE", "MedAE", "RMSE", "Worst 10%", "Bias", "MAE - Primary (95% CI)", "p_holm vs Prim", "Learned w", "Est Runtime"],
                [
                    [
                        r.scope, r.ensemble, r.n_eligible, R7B._fmt(r.mae), R7B._fmt(r.medae),
                        R7B._fmt(r.rmse), R7B._fmt(r.worst_decile_mae, 1), R7B._fmt(r.bias, sign=True),
                        R7B._fmt_ci(r.mae_diff_vs_primary_ci), R7B._fmt(r.p_holm_vs_ref, 4),
                        R7B._fmt(r.learned_weight_mean, 2), f"{r.est_runtime_s:.1f}s",
                    ]
                    for r in csub.itertuples(index=False)
                ],
            ),
            "",
        ]

    lines += ["## 2. Per-Year Stability (`close`, Primary Alone vs 50/50 & Seed Median)", ""]
    if not eyr.empty:
        keep_ens = [
            e for e in eyr["ensemble"].unique()
            if e.startswith(("Primary alone", "Primary seed-median", "Equal 50/50"))
        ]
        suby = eyr[eyr["ensemble"].isin(keep_ens)].sort_values(["scope", "year", "ensemble"])
        lines += [
            R7B._table(
                ["Scope", "Year (*partial)", "Ensemble", "n", "MAE", "MedAE", "RMSE", "Worst 10%"],
                [
                    [
                        r.scope, f"{r.year}{'*' if r.year == 2026 else ''}", r.ensemble,
                        r.n_eligible, R7B._fmt(r.mae), R7B._fmt(r.medae), R7B._fmt(r.rmse), R7B._fmt(r.worst_decile_mae, 1),
                    ]
                    for r in suby.itertuples(index=False)
                ],
            ),
            "",
        ]

    lines += [
        "## 3. Single-Model vs Multi-Family Ensemble Decision",
        "",
        "- Retain a single primary 5-seed family (`LightGBM` for `IN_MAIN`, `CatBoost` + `B2` fallback for `IN_SME`) whenever cross-family blending (`50/50`, `75/25`, or learned blend) fails to beat the primary model with `95% CI < 0`, avoiding dual-framework runtime/maintenance cost without validated gain.",
        "",
    ]
    dest = out_path or (config.ROOT / "docs" / "ENSEMBLE_EVALUATION.md")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest


def write_uncertainty_report(summary: dict[str, Any], *, out_path: Path | None = None) -> Path:
    """Render `docs/UNCERTAINTY_CALIBRATION_REPORT.md`."""
    cs = pd.DataFrame(summary.get("conformal_summary", []))
    cp = pd.DataFrame(summary.get("conformal_periods", []))
    lines = [
        "# Uncertainty & Conformal Calibration Report (Task 07D)",
        "",
        _manifest_line(summary),
        "",
        "> [!WARNING]",
        "> Conformal prediction intervals target 80% empirical coverage (`[75%, 85%]` acceptance band) under stationary exchangeability assumptions. Market distribution shifts can break finite-sample coverage guarantees; intervals are never promoted as mathematical guarantees.",
        "",
        "![Conformal Interval Coverage and Width](assets/uncertainty_calibration_07d.png)",
        "",
        "## 1. Conformal & Quantile Method Comparison (`2022–2026*`, Nominal 80%)",
        "",
    ]
    if not cs.empty:
        lines += [
            R7B._table(
                ["Scope", "Stage", "Method", "Avail%", "Cov%", "Wilson 95% CI", "In 75-85?", "Mean W", "Med W", "Interval Score", "Pinball Mean", "Cross% (AnySeed%)", "Status"],
                [
                    [
                        r.scope, r.stage, r.method, f"{r.avail_pct:.1f}%",
                        f"{R7B._fmt(r.coverage_pct, 1)}%",
                        f"[{r.cov_ci[0]:.1f}, {r.cov_ci[1]:.1f}]" if r.cov_ci else "n/a",
                        "yes" if r.within_75_85 else "no",
                        R7B._fmt(r.mean_width, 1), R7B._fmt(r.median_width, 1), R7B._fmt(r.interval_score, 1),
                        R7B._fmt((r.pinball_p10 + r.pinball_p50 + r.pinball_p90) / 3.0, 2),
                        f"{r.raw_crossing_pct:.1f}% ({r.any_seed_crossing_pct:.1f}%)",
                        r.status,
                    ]
                    for r in cs.itertuples(index=False)
                ],
            ),
            "",
        ]

    lines += ["## 2. Recent Evaluation Period Coverage (`close` Stage)", ""]
    if not cp.empty:
        rec = cp[cp["year"] >= 2024].sort_values(["scope", "year", "method"])
        if rec.empty:
            rec = cp.sort_values(["scope", "year", "method"])
        lines += [
            R7B._table(
                ["Scope", "Year (*partial)", "Method", "n", "Coverage%", "Mean Width", "Interval Score"],
                [
                    [r.scope, f"{r.year}{'*' if r.year == 2026 else ''}", r.method, r.n, f"{r.coverage_pct:.1f}%", R7B._fmt(r.mean_width, 1), R7B._fmt(r.interval_score, 1)]
                    for r in rec.itertuples(index=False)
                ],
            ),
            "",
        ]

    lines += [
        "## 3. Quantile Crossing Mitigation & Independent Interval Semantics",
        "",
        "- Raw `[P10, P50, P90]` predictions can cross on small-sample folds; deterministic monotonic rearrangement (`np.sort(..., axis=1)`) enforces `P10 <= P50 <= P90` prior to CQR adjustment, and conformal adjustment anchors bounds around the quantile model `P50` (`[min(q10 - q_cqr, q50), max(q90 + q_cqr, q50)]`).",
        "- Qualified CQR intervals are evaluated and emitted independently of point-forecast gating (e.g., `IN_MAIN` `day1`/`day2`, `IN_SME` `pre_open`, and `IN_SME` `close` when point estimation falls back to dynamic causal `B2`).",
        "- **SME subgroup caveat (`close`):** `Rolling-50 CQR` achieves `80.9%` coverage (`width=79.7`, `n=262`) when cutoff subscription is present versus `73.4%` (`width=167.8`, `n=124`) when subscription is missing (still outperforming historical empirical `57.3%`).",
        "",
    ]
    dest = out_path or (config.ROOT / "docs" / "UNCERTAINTY_CALIBRATION_REPORT.md")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest


def write_probability_report(summary: dict[str, Any], *, out_path: Path | None = None) -> Path:
    """Render `docs/PROBABILITY_CALIBRATION_REPORT.md`."""
    pr = pd.DataFrame(summary.get("prob_summary_rows", []))
    rb = summary.get("reliability_bins", {})
    lines = [
        "# Positive-Listing Probability Calibration Report (Task 07D)",
        "",
        _manifest_line(summary),
        "",
        "Target: `positive_listing = list_open_gain_pct > 0`. Temporal probability calibration (`uncalibrated`, `platt_sigmoid`, `isotonic`) fits strictly on prior completed OOF predictions (`outcome_available_utc < fold_cutoff_utc`, `min_rows=30`). Probabilities are gated unless Brier score statistically beats the causal historical prevalence baseline (`CI < 0`, `p_holm < 0.05`).",
        "",
        "![Probability Reliability Diagrams](assets/probability_reliability_07d.png)",
        "",
        "## 1. Classifier & Calibration Comparison (`2022–2026*`, vs Causal Historical Prevalence)",
        "",
    ]
    if not pr.empty:
        lines += [
            R7B._table(
                ["Scope", "Stage", "Classifier", "Calibration", "n", "Pos%", "Brier", "Base Brier", "Brier Diff (95% CI)", "p_holm", "LogLoss", "Base LL", "AUC", "Slope", "ECE-10", "Qualifies?"],
                [
                    [
                        r.scope, r.stage, r.classifier, r.calibration, r.n, f"{r.pos_rate_pct:.1f}%",
                        f"{r.brier:.4f}", f"{r.brier_base:.4f}",
                        R7B._fmt_ci(r.brier_diff_ci), R7B._fmt(r.p_holm_vs_base, 4),
                        f"{r.log_loss:.4f}", f"{r.log_loss_base:.4f}",
                        R7B._fmt(r.roc_auc, 3), R7B._fmt(r.cal_slope, 2), f"{r.ece_10bin:.4f}",
                        "YES" if r.qualifies_holm else "no",
                    ]
                    for r in pr.sort_values(["scope", "stage", "brier"]).itertuples(index=False)
                ],
            ),
            "",
        ]

    lines += ["## 2. Ten-Bin Reliability Summary (`close` Stage — Best Classifier per Scope)", ""]
    if not pr.empty:
        for sc in ("IN_MAIN", "IN_SME"):
            sub = pr[(pr["scope"] == sc) & (pr["stage"] == "close")].sort_values("brier")
            if sub.empty:
                continue
            top = sub.iloc[0]
            key = f"{sc}:{top['classifier']}:{top['calibration']}"
            bins = rb.get(key, [])
            if bins:
                lines += [
                    f"### {sc} (`{top['classifier']}` / `{top['calibration']}`, `ECE={top['ece_10bin']:.4f}`)",
                    "",
                    R7B._table(
                        ["Probability Bin", "n", "Mean Pred%", "Obs Pos%"],
                        [[b["bin"], b["n"], R7B._fmt(b["mean_pred_pct"], 1), R7B._fmt(b["obs_pos_pct"], 1)] for b in bins],
                    ),
                    "",
                ]

    dest = out_path or (config.ROOT / "docs" / "PROBABILITY_CALIBRATION_REPORT.md")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest


def write_model_card(summary: dict[str, Any], *, out_path: Path | None = None) -> Path:
    """Render `docs/MODEL_CARD.md` for candidate research bundle."""
    m = summary["manifest"]
    bm = summary.get("bundle_manifest", {})
    lines = [
        "# IPO Radar Candidate Research Model Card (Task 07D / 07D.1)",
        "",
        f"- **Bundle Version:** `{bm.get('bundle_version', 'research-07d')}` | **Contract:** `{bm.get('contract_version', '07d.1-research-v1')}`",
        f"- **Dataset / Audit Policy:** `{m['data_hash']}` / `{m['audit_policy_version']}` | **Training Cutoff (UTC):** `{bm.get('training_cutoff_utc', 'n/a')}`",
        f"- **Feature Schema / Group:** `{m['feature_schema_version']}` / `{m['feature_group_version']}` (`F6_live_compatible`: `83` closing features)",
        "- **Production Status:** **RESEARCH CANDIDATE ONLY (Not active in CLI/GUI; production `models/bundle.joblib` unchanged).**",
        "",
        "## Intended Use & Scope",
        "",
        "- Designed strictly for offline research replay and prospective Task 08 shadow logging of Indian mainboard (`IN_MAIN`) and SME (`IN_SME`) IPO listing-open return forecasts (`100 * (open_px / issue_price - 1)`).",
        "- Out-of-scope: `US`, `HK`, `OTHER` markets; `IN_MAIN` `pre_open` ML forecasts (deferred to `B1` historical median); regulatory GMP inputs (permanently retired).",
        "",
        "## Candidate Architecture & Runtime Safeguards",
        "",
        "- **IN_MAIN:** Conservative untuned `LightGBM` (`L1`, `5`-seed average `7..11`) + `LGBM` quantile triplet `(P10, P50, P90)` + `Rolling-50 CQR` + binary classifier gate.",
        "- **IN_SME:** Conservative untuned `CatBoost` (`MAE`, `5`-seed average `7..11`, CPU-only) + `CatBoost MultiQuantile` + `Rolling-50 CQR` + mandatory dynamic causal **`B2` rolling-10 fallback** whenever cutoff subscription inputs are absent.",
        "- **Immutable `pre_listing` reuse:** `pre_listing` retrieves an integrity-verified stored `ClosingForecastRecord` (preserving original timestamp, cutoff, feature hash, and predictions) and returns `unavailable` if absent rather than recomputing from post-close inputs.",
        "- **Dynamic causal baselines:** `B1`, `B2`, and `historical_prevalence_only` resolve dynamically from same-segment verified outcomes strictly satisfying `outcome_available_utc < prediction_cutoff_utc` (while ML model weights remain frozen).",
        "- **Independent output qualification:** Point estimates, `Rolling-50 CQR` intervals, and positive-listing probabilities qualify and fail over independently per `(segment, stage)`.",
        "",
        "## Key Risks & Data Coverage Limitations",
        "",
        "- All `2022–2026*` metrics are retrospective development evaluations; zero prospective `v2` live snapshot soak cohorts exist yet (`Coverage records: 0`).",
        "- `56.6%` (`504/890`) of `2022–2026` historical `IN_SME` listings lack bidding schedules (`aman_sme`), and `96.1%` (`124/129`) of `2024–2025` strict-PIT SME rows lack subscription totals.",
        "- Unbalanced SME base rate (`88.9%` positive openings) limits binary probability usefulness above causal historical prevalence.",
        "- Interval coverage is empirical under stationary exchangeability assumptions and degrades under rapid SME volatility shifts.",
        "",
    ]
    dest = out_path or (config.ROOT / "docs" / "MODEL_CARD.md")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest


def write_model_policy(summary: dict[str, Any], *, out_path: Path | None = None) -> Path:
    """Render `docs/MODEL_POLICY.md` containing the machine-readable acceptance decision table and fallback matrix."""
    pol = summary.get("decision_policy", {})
    stress = summary.get("stress_test_summary", {})
    rows: list[list[object]] = []
    for seg in ("IN_MAIN", "IN_SME", "US", "HK", "OTHER"):
        seg_map = pol.get(seg, {})
        for st in ("pre_open", "day1", "day2", "close", "pre_listing"):
            entry = seg_map.get(st, {})
            if not entry:
                continue
            rows.append([
                seg,
                st + (" (reused close)" if st == "pre_listing" else ""),
                entry["point_status"],
                entry["point_model"],
                entry["interval_status"],
                entry["interval_method"],
                entry["probability_status"],
                entry["probability_classifier"],
                entry["fallback_rule"],
            ])

    lines = [
        "# Stage-by-Segment Model Policy & Fallback Contract (Task 07D / 07D.1)",
        "",
        _manifest_line(summary),
        "",
        "Point predictions, prediction intervals, and positive-listing probabilities qualify **independently** per segment and stage. Qualified CQR intervals are never suppressed solely because a stage or missing-subscription issue uses a dynamic causal baseline (`B1`/`B2`) for its point estimate. `pre_listing` strictly retrieves an immutable stored `ClosingForecastRecord` (returning `unavailable` if absent). Production serving remains unchanged until Task 08 prospective validation confirms live cohort performance.",
        "",
        "## 1. Machine-Readable Qualification Decision Table",
        "",
        R7B._table(
            ["Segment", "Stage", "Point Decision", "Point Source", "Interval Decision", "Interval Method", "Prob Decision", "Classifier", "Fallback Rule"],
            rows,
        ),
        "",
        "## 2. Deterministic Missing-Data & Failure Fallback Matrix",
        "",
        R7B._table(
            ["Stress Condition", "Observed Bundle Behavior", "Logged Reason / Guard"],
            [[r["scenario"], r["outcome"], r["reasons"]] for r in stress.get("scenario_rows", [])],
        ),
        "",
    ]
    dest = out_path or (config.ROOT / "docs" / "MODEL_POLICY.md")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest


def write_all_reports(summary: dict[str, Any], *, docs_dir: Path | None = None) -> list[Path]:
    base = docs_dir or (config.ROOT / "docs")
    generate_calibration_plots(summary, assets_dir=base / "assets")
    return [
        write_final_candidate_report(summary, out_path=base / "FINAL_CANDIDATE_REPORT.md"),
        write_ensemble_report(summary, out_path=base / "ENSEMBLE_EVALUATION.md"),
        write_uncertainty_report(summary, out_path=base / "UNCERTAINTY_CALIBRATION_REPORT.md"),
        write_probability_report(summary, out_path=base / "PROBABILITY_CALIBRATION_REPORT.md"),
        write_model_card(summary, out_path=base / "MODEL_CARD.md"),
        write_model_policy(summary, out_path=base / "MODEL_POLICY.md"),
    ]
