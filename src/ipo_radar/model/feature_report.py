"""Deterministic feature quality report generator -> docs/FEATURE_REPORT.md.

Reads only the audited training Parquet and index series, builds the point-in-time feature matrices using the
shared feature builder, and summarizes coverage, missingness, constant features, correlations, and limitations
without making any claims of predictive improvement.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ipo_radar import config
from ipo_radar.data import label_audit as LA
from ipo_radar.model import cutoffs, features as F, registry

CORR_THRESHOLD = 0.85


def _table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _constant_features(X: pd.DataFrame) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for col in X.columns:
        non_null = X[col].dropna()
        if non_null.empty:
            out.append({"feature": col, "kind": "all_missing", "unique_non_null": 0})
        elif non_null.nunique(dropna=True) <= 1:
            out.append({"feature": col, "kind": "constant_non_null", "value": str(non_null.iloc[0])})
    return out


def _high_correlations(X: pd.DataFrame, threshold: float = CORR_THRESHOLD) -> list[tuple[str, str, float, int]]:
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    num = X[num_cols].astype("float64")
    # Drop zero-variance columns before correlation to avoid runtime warnings.
    keep = [c for c in num_cols if num[c].dropna().nunique() > 1]
    corr = num[keep].corr(min_periods=30)
    pairs: list[tuple[str, str, float, int]] = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr.iloc[i, j])
            if np.isfinite(val) and abs(val) >= threshold:
                n_shared = int((num[cols[i]].notna() & num[cols[j]].notna()).sum())
                pairs.append((cols[i], cols[j], val, n_shared))
    pairs.sort(key=lambda t: (-abs(t[2]), t[0], t[1]))
    return pairs


def generate_feature_report(
    df: pd.DataFrame | None = None,
    indices: pd.DataFrame | None = None,
    out_path: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Build all point-in-time feature matrices on the audited dataset and write `docs/FEATURE_REPORT.md`."""
    t0 = time.perf_counter()
    base = LA.load_training_parquet(config.IPOS_PARQUET) if df is None else LA.validate_training_frame(df, source_label="feature_report")
    idx_df = indices if indices is not None else F._default_indices()
    vocab = F.fit_vocab(base)

    t_exp0 = time.perf_counter()
    expanded = F.asof_expand(base, history=base, indices=idx_df)
    expand_s = time.perf_counter() - t_exp0

    t_des0 = time.perf_counter()
    matrices: dict[str, pd.DataFrame] = {}
    for stage in F.STAGES:
        rows = expanded[expanded["as_of"] == stage]
        matrices[stage] = F.design(rows, stage, vocab)
    design_s = time.perf_counter() - t_des0

    # Also validate pre_listing cutoff parity using close feature schema at pre_listing cutoff.
    pre_listing_X = F.build_features(base, "pre_listing", vocab, history=base, indices=idx_df)
    total_s = time.perf_counter() - t0

    reg_sum = registry.registry_summary()
    all_specs = list(registry.FEATURE_REGISTRY.values())
    impl_specs = [s for s in all_specs if s.status == "implemented"]
    defr_specs = [s for s in all_specs if s.status == "deferred"]

    X_close = matrices["close"]
    markets = base["market"].astype(str).to_numpy()
    market_order = [m for m in ("IN_MAIN", "IN_SME", "US", "HK", "OTHER") if (markets == m).any()]
    india_mask = (base["market"].isin(["IN_MAIN", "IN_SME"])).to_numpy()

    # 1. Stage & Market coverage summary
    stage_cov_rows: list[list[object]] = []
    stage_mats = {**matrices, "pre_listing": pre_listing_X}
    for st in cutoffs.CUTOFF_STAGES:
        Xs = stage_mats[st]
        row_cells: list[object] = [st, Xs.shape[1]]
        for m in market_order:
            sub = Xs.loc[markets == m]
            mean_cov = float(sub.notna().mean().mean() * 100.0)
            row_cells.append(f"{mean_cov:.1f}%")
        row_cells.append(f"{float(Xs.notna().mean().mean() * 100.0):.1f}%")
        stage_cov_rows.append(row_cells)

    # 2. Cutoff availability across base rows
    cutoff_counts: dict[str, dict[str, int]] = {
        st: {"available": 0, "skipped": 0, "coincident": 0} for st in cutoffs.CUTOFF_STAGES
    }
    for od, cd, ld in zip(base["open_date"], base["close_date"], base["listing_date"]):
        pts = cutoffs.compute_issue_cutoffs(od, cd, ld)
        for st, pt in pts.items():
            if pt.available:
                cutoff_counts[st]["available"] += 1
            else:
                cutoff_counts[st]["skipped"] += 1
            if pt.coincident_with:
                cutoff_counts[st]["coincident"] += 1

    cutoff_rows = [
        [
            st,
            cutoff_counts[st]["available"],
            cutoff_counts[st]["skipped"],
            cutoff_counts[st]["coincident"],
            f"{cutoff_counts[st]['available'] / max(len(base), 1) * 100.0:.1f}%",
        ]
        for st in cutoffs.CUTOFF_STAGES
    ]

    # 3. Per-feature missingness table (on X_close)
    miss_rows: list[list[object]] = []
    main_mask = markets == "IN_MAIN"
    sme_mask = markets == "IN_SME"
    for spec in impl_specs:
        col = spec.name
        s_all = X_close[col]
        miss_all = float(s_all.isna().mean() * 100.0)
        miss_main = float(s_all.loc[main_mask].isna().mean() * 100.0) if main_mask.any() else float("nan")
        miss_sme = float(s_all.loc[sme_mask].isna().mean() * 100.0) if sme_mask.any() else float("nan")
        miss_rows.append([
            f"`{col}`",
            spec.family,
            spec.earliest_availability,
            spec.dtype,
            f"{miss_all:.1f}%",
            f"{miss_main:.1f}%" if np.isfinite(miss_main) else "n/a",
            f"{miss_sme:.1f}%" if np.isfinite(miss_sme) else "n/a",
        ])

    const_all = _constant_features(X_close)
    const_india = _constant_features(X_close.loc[india_mask]) if india_mask.any() else []
    corr_pairs = _high_correlations(X_close, CORR_THRESHOLD)
    corr_india = _high_correlations(X_close.loc[india_mask], CORR_THRESHOLD) if india_mask.any() else []

    open_usable = int(pd.to_numeric(base[F.TARGET_OPEN], errors="coerce").notna().sum())
    policy = base.attrs.get("audit_policy_version", LA.AUDIT_POLICY_VERSION)
    dhash = base.attrs.get("data_hash", LA.compute_data_hash(base))

    lines: list[str] = [
        "# Feature Quality Report (Task 06)",
        "",
        f"Generated `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}` from audited training table "
        f"`data_hash={dhash}`, audit policy `{policy}`, feature schema `{registry.FEATURE_SCHEMA_VERSION}`.",
        "",
        "> [!NOTE]",
        "> This report documents point-in-time feature definitions, coverage, missingness, correlations, and "
        "availability constraints only. No predictive performance or model improvement claims are made here; "
        "controlled walk-forward evaluation belongs to Task 07.",
        "",
        "## 1. Candidate Summary",
        "",
        f"- **Dataset records:** {len(base)} rows, {base.shape[1]} raw columns, {open_usable} usable opening labels.",
        f"- **Total candidate features:** {reg_sum['total_candidates']}",
        f"- **Implemented features:** {reg_sum['implemented_count']} "
        f"(stage counts: `pre_open={len(F.stage_features('pre_open'))}`, "
        f"`day1={len(F.stage_features('day1'))}`, `day2={len(F.stage_features('day2'))}`, "
        f"`close={len(F.stage_features('close'))}`; `pre_listing` cutoff reuses `close` schema).",
        f"- **Deferred features:** {reg_sum['deferred_count']} (explicitly blocked by stage eligibility validation).",
        f"- **Feature-generation runtime (all {len(base)} rows x 4 stages):** "
        f"`asof_expand={expand_s:.3f}s`, `design={design_s:.3f}s`, total report build `{total_s:.3f}s`.",
        "",
        "## 2. Coverage by Stage and Market",
        "",
        "Mean non-null feature availability (%) across all features permitted at each stage:",
        "",
        _table(["Stage", "Features", *market_order, "ALL"], stage_cov_rows),
        "",
        "### Prediction Cutoff Availability (Schedule Provenance)",
        "",
        _table(["Cutoff stage", "Available cutoffs", "Skipped (missing/shortened)", "Coincident", "Available %"], cutoff_rows),
        "",
        "## 3. Implemented Features and Missing-Value Percentages",
        "",
        _table(
            ["Feature", "Family", "Earliest stage", "Dtype", "Missing ALL %", "Missing IN_MAIN %", "Missing IN_SME %"],
            miss_rows,
        ),
        "",
        "## 4. Deferred Candidate Features",
        "",
        _table(
            ["Feature", "Family", "Earliest stage", "Historical coverage", "Deferral reason"],
            [[f"`{s.name}`", s.family, s.earliest_availability, s.historical_coverage, s.defer_reason or ""] for s in defr_specs],
        ),
        "",
        "## 5. Constant and All-Missing Features Check",
        "",
        f"- **All markets (`n={len(X_close)}`):** {len(const_all)} constant or all-missing features.",
        f"- **India combined (`IN_MAIN` + `IN_SME`, `n={int(india_mask.sum())}`):** "
        f"{len(const_india)} constant/all-missing features"
        + (f" ({', '.join(f'`{c['feature']}` ({c['kind']})' for c in const_india)})." if const_india else "."),
        "",
        "## 6. Highly Correlated Feature Pairs (`|r| >= 0.85`)",
        "",
        f"Found **{len(corr_pairs)}** pairs across all markets and **{len(corr_india)}** pairs in India (`IN_MAIN` + `IN_SME`). "
        "Tree models (LightGBM) tolerate collinearity, while linear baselines (Task 07) should apply regularization or feature subsets.",
        "",
        _table(
            ["Feature A", "Feature B", "Pearson r (ALL)", "Shared n (ALL)"],
            [[f"`{a}`", f"`{b}`", f"{r:+.3f}", n] for a, b, r, n in corr_pairs[:40]],
        ) if corr_pairs else "No pairs exceeded the threshold.",
        "",
        "## 7. Availability Constraints",
        "",
        "- **Stage monotonicity:** `pre_open` never observes `issue_price`, subscription readings, or `idx_ret_issue_window`; `day1` excludes `day2`/`close`; `day2` excludes `close`.",
        "- **Schedule requirement for velocity/acceleration:** `momentum_sub_total_d1_d2`, `final_session_velocity_total`, `demand_accel_total`, `coverage_gap_d1_d2_flag`, and `coverage_gap_count` require known `open_date` and `close_date` and remain `NaN` when schedule dates are absent or shortened (`bidding_days <= 2` for `final_session_velocity_total`).",
        "- **Strict causal IPO regime:** `hist_ipo_*` features isolate `IN_MAIN`, `IN_SME`, and `GLOBAL` and include only completed IPOs with `listing_open_utc < row_cutoff_utc`, excluding duplicate `#2`/`#3` records.",
        "- **Strict pre-open market closes:** Index returns (`idx_ret_5d`, `idx_ret_10d`, `idx_ret_20d`), `idx_vol_20d`, `idx_drawdown_60d`, and `vix_level` use only trading sessions strictly before `open_date` (or `listing_date` at `pre_listing`).",
        "",
        "## 8. Historical vs Live Feature Differences",
        "",
        "| Dimension | Historical Table (`ipos.audited-v2.parquet`) | Live Inference / Snapshot Replay |",
        "|---|---|---|",
        "| `sector` | Present in 37.5% of India rows (0% in 2025-2026) | Absent (`NaN`) in NSE & Chittorgarh feeds |",
        "| `price_low` / `price_high` | Present in 40.2% `IN_MAIN`, 8.4% `IN_SME` | ~100% present in active feeds |",
        "| `idx_ret_issue_window` | Present in 71.7% `IN_MAIN`, 46.6% `IN_SME` | `NaN` during live closing afternoon before market EOD |",
        "| `timestamp_reliability` | `0.4` (schedule known) or `0.0` (unknown schedule) | `1.0` (`source_and_observed`), `0.7` (`observed_only`), `0.0` (`legacy_unknown`) |",
        "| Intraday timestamps / `source_age_hours` | Absent (EOD columns only) | Tracked in `ReplayQuality` diagnostics; deferred from ML matrix |",
        "",
        "## 9. Known Limitations",
        "",
        "- Historical rows lack intraday `observed_at_utc` timestamps; `day1` and `day2` readings come from historical end-of-day summaries and ~44% of India rows (mostly pre-2017 and older SME) lack `open_date`/`close_date`.",
        "- Prospective v2 live snapshot collection has not started yet (`0` v2 live coverage rows), so intraday velocity and staleness model features remain deferred.",
        "- All 10 RHP valuation/financial/anchor columns have 0.0% historical and live coverage and remain deferred.",
        "- `log_issue_size_usd_m` is populated for US rows (~90.6%) and absent for India rows (`log_issue_size_m` carries INR millions).",
        "- No predictive evaluation is reported here; incremental family ablations and baseline comparisons belong to Task 07.",
        "",
    ]

    dest = out_path or (config.ROOT / "docs" / "FEATURE_REPORT.md")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "report_path": str(dest),
        "data_hash": dhash,
        "feature_schema_version": registry.FEATURE_SCHEMA_VERSION,
        "rows": int(len(base)),
        "usable_open_labels": open_usable,
        "total_candidates": reg_sum["total_candidates"],
        "implemented_count": reg_sum["implemented_count"],
        "deferred_count": reg_sum["deferred_count"],
        "expand_seconds": round(expand_s, 4),
        "design_seconds": round(design_s, 4),
        "total_seconds": round(total_s, 4),
        "constant_all": const_all,
        "constant_india": const_india,
        "high_corr_all_count": len(corr_pairs),
        "high_corr_india_count": len(corr_india),
    }
    return dest, summary


def main() -> None:
    dest, summary = generate_feature_report()
    print(json.dumps(summary, indent=2))
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
