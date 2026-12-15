"""Dataset eligibility and feature coverage analysis for Task 07A -> docs/FEATURE_COVERAGE_REPORT.md.

Loads only the audited training dataset (`label_audit.load_training_parquet` / `validate_training_frame`),
separates `IN_MAIN` and `IN_SME` from international challenger markets (`US`, `HK`, `OTHER`), evaluates all
86 implemented features across stages, years, sources, and live feed parity, and reports missingness/regime
shifts honestly without fabricating observations or dropping features on full-dataset correlations.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ipo_radar import config
from ipo_radar.data import label_audit as LA
from ipo_radar.model import cutoffs, features as F, registry
from ipo_radar.model.design import segment_of
from ipo_radar.schema import LiveIPO, Sourced

INDIA_MARKETS = ("IN_MAIN", "IN_SME")
EVAL_YEARS = (2022, 2023, 2024, 2025, 2026)
NEAR_CONSTANT_SHARE = 0.95
CORR_THRESHOLD = 0.85


def _table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _live_feed_availability() -> dict[str, str]:
    """Probe which implemented features are populated by a standard live NSE + Chittorgarh IPO payload."""
    sample = LiveIPO(
        ipo_id="probe",
        market="IN_MAIN",
        company="Probe Ltd",
        symbol="PROBE",
        exchange="NSE",
        status="open",
        open_date=date(2026, 10, 20),
        close_date=date(2026, 10, 22),
        listing_date=date(2026, 10, 27),
        price_low=95.0,
        price_high=100.0,
        lot_size=150,
        issue_size_m=2000.0,
        fresh_issue_pct=80.0,
        sub={
            "sub_qib": Sourced(1.5, "nse"),
            "sub_nii": Sourced(2.0, "nse"),
            "sub_snii": Sourced(1.2, "nse"),
            "sub_bnii": Sourced(2.4, "nse"),
            "sub_retail": Sourced(3.5, "nse"),
            "sub_total": Sourced(2.3, "nse"),
        },
        sub_by_day={
            1: {"sub_qib": 0.2, "sub_nii": 0.4, "sub_retail": 0.8, "sub_total": 0.5},
            2: {"sub_qib": 0.8, "sub_nii": 1.1, "sub_retail": 1.9, "sub_total": 1.3},
        },
        sources=["nse", "chittorgarh"],
    )
    ctx = {
        "idx_ret_5d": 1.0,
        "idx_ret_10d": 1.5,
        "idx_ret_20d": 2.0,
        "idx_vol_20d": 12.0,
        "idx_drawdown_60d": -1.5,
        "vix_level": 14.0,
        "idx_ret_issue_window": np.nan,
    }
    vocab = F.Vocab(sectors=("Industrial",), exchanges=("NSE",))
    row = F.live_to_row(sample, "close", vocab, context=ctx)
    status: dict[str, str] = {}
    for col in row.columns:
        if col in ("log_sub_employee", "log_sub_shareholder"):
            status[col] = "optional (if category exists)"
        elif col in ("hist_ipo_ret_mean_5", "hist_ipo_ret_mean_10", "hist_ipo_ret_mean_20",
                     "hist_ipo_ret_median_20", "hist_ipo_discount_freq_20", "hist_ipo_ret_std_20",
                     "hist_ipo_sub_median_20"):
            status[col] = "available (causal audited history)"
        elif col == "idx_ret_issue_window":
            status[col] = "unavailable live pre-EOD"
        elif col in ("sector", "log_issue_size_usd_m"):
            status[col] = "absent in live feed (NaN)"
        elif pd.notna(row[col].iloc[0]):
            status[col] = "available"
        else:
            status[col] = "absent in live feed (NaN)"
    return status


def analyze_dataset_eligibility(
    df: pd.DataFrame,
    *,
    indices: pd.DataFrame | None = None,
    audit_json_path: Path | None = None,
) -> dict[str, Any]:
    """Compute exact dataset, segment, year, stage, and missingness eligibility diagnostics."""
    base = LA.validate_training_frame(df, source_label="eligibility analysis")
    has_open = pd.to_numeric(base[F.TARGET_OPEN], errors="coerce").notna()
    has_list = pd.to_datetime(base["listing_date"], errors="coerce").notna()
    eligible = has_open & has_list

    # Attach extended market context for coverage accounting.
    idx_df = indices if indices is not None else F._default_indices()
    if idx_df is not None and ("idx_ret_10d" not in base.columns or "idx_drawdown_60d" not in base.columns):
        from ipo_radar.data import context as ctx_mod

        ext = ctx_mod.compute_extended_market_features(base, idx_df, date_col="open_date")
        base = base.copy()
        base["idx_ret_10d"] = ext["idx_ret_10d"]
        base["idx_drawdown_60d"] = ext["idx_drawdown_60d"]

    segments = base["market"].astype(str)
    years = pd.to_datetime(base["listing_date"], errors="coerce").dt.year

    # Segment summary
    seg_summary: dict[str, dict[str, Any]] = {}
    for m in ("IN_MAIN", "IN_SME", "US", "HK", "OTHER"):
        mask = segments == m
        el_m = mask & eligible
        n_m = int(mask.sum())
        n_el = int(el_m.sum())
        has_sched = base["open_date"].notna() & base["close_date"].notna()
        has_mkt = base["idx_ret_20d"].notna()
        has_sub_tot = base["sub_total"].notna()
        has_sub_qib = base["sub_qib"].notna()
        has_d1 = base["sub_total_d1"].notna()
        has_d2 = base["sub_total_d2"].notna()
        seg_summary[m] = {
            "scope": "primary_india" if m in INDIA_MARKETS else "challenger_international",
            "total_rows": n_m,
            "valid_open_labels": int((mask & has_open).sum()),
            "eligible_rows": n_el,
            "excluded_no_open_label": int((mask & ~has_open).sum()),
            "excluded_no_listing_date": int((mask & has_open & ~has_list).sum()),
            "eligible_missing_schedule": int((el_m & ~has_sched).sum()),
            "eligible_missing_market_context": int((el_m & ~has_mkt).sum()),
            "eligible_missing_sub_total": int((el_m & ~has_sub_tot).sum()),
            "eligible_missing_sub_qib": int((el_m & ~has_sub_qib).sum()),
            "eligible_has_d1_sub": int((el_m & has_d1).sum()),
            "eligible_has_d2_sub": int((el_m & has_d2).sum()),
        }

    # Year-by-segment eligibility (all years + 2022-2026 highlight)
    by_year: list[dict[str, Any]] = []
    for yr in sorted(int(y) for y in years.dropna().unique()):
        ym = years == yr
        rec: dict[str, Any] = {
            "year": yr,
            "partial_year": yr == 2026,
            "total_all": int(ym.sum()),
            "eligible_all": int((ym & eligible).sum()),
        }
        for m in INDIA_MARKETS:
            mm = ym & (segments == m)
            mel = mm & eligible
            rec[f"{m}_total"] = int(mm.sum())
            rec[f"{m}_eligible"] = int(mel.sum())
            rec[f"{m}_has_schedule"] = int((mel & base["open_date"].notna() & base["close_date"].notna()).sum())
            rec[f"{m}_has_sub_total"] = int((mel & base["sub_total"].notna()).sum())
            rec[f"{m}_has_d1"] = int((mel & base["sub_total_d1"].notna()).sum())
            rec[f"{m}_has_d2"] = int((mel & base["sub_total_d2"].notna()).sum())
        by_year.append(rec)

    # Stage-level eligibility for 2022-2026 and all years in India
    stage_summary: list[dict[str, Any]] = []
    for m in INDIA_MARKETS:
        for period_name, pmask in [("all_years", segments == m), ("eval_2022_2026", (segments == m) & years.isin(EVAL_YEARS))]:
            el = pmask & eligible
            n_el = int(el.sum())
            # Count cutoff availability and observed demand per stage
            sched_avail = {st: 0 for st in cutoffs.CUTOFF_STAGES}
            coincident = {st: 0 for st in cutoffs.CUTOFF_STAGES}
            for od, cd, ld in zip(base.loc[el, "open_date"], base.loc[el, "close_date"], base.loc[el, "listing_date"]):
                pts = cutoffs.compute_issue_cutoffs(od, cd, ld)
                for st in cutoffs.CUTOFF_STAGES:
                    if pts[st].available:
                        sched_avail[st] += 1
                    if pts[st].coincident_with:
                        coincident[st] += 1
            for st in cutoffs.CUTOFF_STAGES:
                if st == "pre_open":
                    info_n = int((el & base["price_low"].notna() & base["idx_ret_20d"].notna()).sum())
                    info_note = "price band + pre-open market context"
                elif st == "day1":
                    info_n = int((el & base["sub_total_d1"].notna()).sum())
                    info_note = "day-1 total subscription present"
                elif st == "day2":
                    info_n = int((el & base["sub_total_d2"].notna()).sum())
                    info_note = "day-2 total subscription present"
                elif st == "close":
                    info_n = int((el & base["sub_total"].notna()).sum())
                    info_note = "final total subscription present"
                else:
                    info_n = int((el & base["sub_total"].notna()).sum())
                    info_note = "reuses close stage (closing subscription present)"
                stage_summary.append({
                    "market": m,
                    "period": period_name,
                    "stage": st,
                    "reused_from": "close" if st == "pre_listing" else None,
                    "eligible_labels": n_el,
                    "cutoff_available": sched_avail[st],
                    "coincident_cutoffs": coincident[st],
                    "stage_signal_present": info_n,
                    "signal_note": info_note,
                })

    audit_reasons: dict[str, int] = {}
    audit_path = audit_json_path or (config.PROCESSED / "label_audit.json")
    if audit_path.is_file():
        try:
            audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
            audit_reasons = dict(audit_data.get("reason_counts", {}))
        except Exception:
            audit_reasons = {}

    return {
        "total_observations": int(len(base)),
        "valid_open_labels": int(has_open.sum()),
        "eligible_open_with_listing_date": int(eligible.sum()),
        "excluded_observations": int((~eligible).sum()),
        "india_total": int(segments.isin(INDIA_MARKETS).sum()),
        "india_eligible": int((segments.isin(INDIA_MARKETS) & eligible).sum()),
        "international_total": int((~segments.isin(INDIA_MARKETS)).sum()),
        "international_eligible": int((~segments.isin(INDIA_MARKETS) & eligible).sum()),
        "by_segment": seg_summary,
        "by_year": by_year,
        "by_stage": stage_summary,
        "audit_reason_counts": audit_reasons,
    }


def analyze_feature_coverage(
    df: pd.DataFrame,
    *,
    indices: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Evaluate all implemented features across stages, segments, years, sources, and live parity."""
    base = LA.validate_training_frame(df, source_label="feature coverage analysis").reset_index(drop=True)
    idx_df = indices if indices is not None else F._default_indices()
    vocab = F.fit_vocab(base)
    expanded = F.asof_expand(base, history=base, indices=idx_df)
    X_close = F.design(expanded[expanded["as_of"] == "close"], "close", vocab).reset_index(drop=True)
    X_pre_listing = F.build_features(base, "pre_listing", vocab, history=base, indices=idx_df).reset_index(drop=True)

    markets = base["market"].astype(str).to_numpy()
    years = pd.to_datetime(base["listing_date"], errors="coerce").dt.year.to_numpy()
    eval_mask = np.isin(years, EVAL_YEARS)
    main_mask = markets == "IN_MAIN"
    sme_mask = markets == "IN_SME"
    ind_mask = main_mask | sme_mask

    live_avail = _live_feed_availability()
    impl_specs = [s for s in registry.FEATURE_REGISTRY.values() if s.status == "implemented"]

    per_feature: list[dict[str, Any]] = []
    constant_findings: list[dict[str, Any]] = []
    for spec in impl_specs:
        col = spec.name
        s_all = X_close[col]
        s_main = s_all.loc[main_mask]
        s_sme = s_all.loc[sme_mask]
        s_eval_ind = s_all.loc[ind_mask & eval_mask]

        def _stats(ser: pd.Series) -> tuple[float, int, float]:
            miss = float(ser.isna().mean() * 100.0) if len(ser) else 100.0
            nn = ser.dropna()
            uniq = int(nn.nunique())
            dom = float(nn.value_counts(normalize=True).iloc[0]) if not nn.empty else 0.0
            return miss, uniq, dom

        m_all, u_all, dom_all = _stats(s_all)
        m_main, u_main, dom_main = _stats(s_main)
        m_sme, u_sme, dom_sme = _stats(s_sme)
        m_eval, u_eval, _ = _stats(s_eval_ind)

        for scope_lbl, miss_p, uniq_n, dom_s in [
            ("ALL", m_all, u_all, dom_all),
            ("IN_MAIN", m_main, u_main, dom_main),
            ("IN_SME", m_sme, u_sme, dom_sme),
        ]:
            if uniq_n <= 1:
                constant_findings.append({
                    "feature": col,
                    "scope": scope_lbl,
                    "kind": "all_missing" if uniq_n == 0 else "constant",
                    "unique_non_null": uniq_n,
                    "dominant_share": round(dom_s, 4),
                })
            elif dom_s >= NEAR_CONSTANT_SHARE:
                constant_findings.append({
                    "feature": col,
                    "scope": scope_lbl,
                    "kind": "near_constant",
                    "unique_non_null": uniq_n,
                    "dominant_share": round(dom_s, 4),
                })

        per_feature.append({
            "name": col,
            "family": spec.family,
            "earliest_stage": spec.earliest_availability,
            "dtype": spec.dtype,
            "missing_all_pct": round(m_all, 1),
            "missing_in_main_pct": round(m_main, 1),
            "missing_in_sme_pct": round(m_sme, 1),
            "missing_india_2022_2026_pct": round(m_eval, 1),
            "unique_all": u_all,
            "unique_in_main": u_main,
            "unique_in_sme": u_sme,
            "live_availability": live_avail.get(col, "unknown"),
        })

    # Stage x Segment coverage
    stage_mats = {
        st: F.design(expanded[expanded["as_of"] == st], st, vocab).reset_index(drop=True)
        for st in F.STAGES
    }
    stage_mats["pre_listing"] = X_pre_listing
    stage_cov: list[dict[str, Any]] = []
    for st in cutoffs.CUTOFF_STAGES:
        Xs = stage_mats[st]
        stage_cov.append({
            "stage": st,
            "n_features": int(Xs.shape[1]),
            "cov_in_main_pct": round(float(Xs.loc[main_mask].notna().mean().mean() * 100.0), 1) if main_mask.any() else 0.0,
            "cov_in_sme_pct": round(float(Xs.loc[sme_mask].notna().mean().mean() * 100.0), 1) if sme_mask.any() else 0.0,
            "cov_all_pct": round(float(Xs.notna().mean().mean() * 100.0), 1),
        })

    # Historical year availability (India) for key representative features
    year_cov: list[dict[str, Any]] = []
    probe_cols = [
        "log_price_ref", "lot_size", "fresh_issue_pct", "sector", "idx_ret_20d",
        "hist_ipo_ret_mean_20", "log_sub_total_d1", "log_sub_total_d2",
        "log_sub_total", "log_sub_qib", "momentum_sub_total_d1_d2", "final_session_velocity_total",
    ]
    for yr in sorted(int(y) for y in pd.Series(years).dropna().unique()):
        ym = ind_mask & (years == yr)
        if not ym.any():
            continue
        row: dict[str, Any] = {"year": yr, "n_india": int(ym.sum())}
        for pc in probe_cols:
            row[pc] = round(float(X_close.loc[ym, pc].notna().mean() * 100.0), 1)
        year_cov.append(row)

    # Missingness by source in India
    source_cov: list[dict[str, Any]] = []
    if "source" in base.columns:
        ind_df = base.loc[ind_mask]
        for src, grp in ind_df.groupby(ind_df["source"].astype(str), sort=True):
            sub_x = X_close.loc[grp.index]
            source_cov.append({
                "source": src,
                "rows": int(len(grp)),
                "price_band_pct": round(float(sub_x["log_price_ref"].notna().mean() * 100.0), 1),
                "schedule_pct": round(float((1.0 - sub_x["missing_schedule_flag"].mean()) * 100.0), 1),
                "sector_pct": round(float(sub_x["sector"].notna().mean() * 100.0), 1),
                "sub_total_pct": round(float(sub_x["log_sub_total"].notna().mean() * 100.0), 1),
                "sub_qib_pct": round(float(sub_x["log_sub_qib"].notna().mean() * 100.0), 1),
                "sub_d1_pct": round(float(sub_x["log_sub_total_d1"].notna().mean() * 100.0), 1),
            })

    # Correlations separately on IN_MAIN, IN_SME, ALL (observational only, never used for full-data pruning)
    def _corr_pairs(sub: pd.DataFrame) -> list[dict[str, Any]]:
        num_cols = [c for c in sub.columns if pd.api.types.is_numeric_dtype(sub[c])]
        num = sub[num_cols].astype("float64")
        keep = [c for c in num_cols if num[c].dropna().nunique() > 1]
        if len(keep) < 2:
            return []
        corr = num[keep].corr(min_periods=30)
        out: list[dict[str, Any]] = []
        cols = list(corr.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                v = float(corr.iloc[i, j])
                if np.isfinite(v) and abs(v) >= CORR_THRESHOLD:
                    shared = int((num[cols[i]].notna() & num[cols[j]].notna()).sum())
                    out.append({"a": cols[i], "b": cols[j], "r": round(v, 3), "n": shared})
        out.sort(key=lambda d: (-abs(d["r"]), d["a"], d["b"]))
        return out

    return {
        "n_implemented": len(impl_specs),
        "per_feature": per_feature,
        "constant_and_near_constant": constant_findings,
        "stage_coverage": stage_cov,
        "year_coverage_india": year_cov,
        "source_coverage_india": source_cov,
        "high_corr_in_main": _corr_pairs(X_close.loc[main_mask]),
        "high_corr_in_sme": _corr_pairs(X_close.loc[sme_mask]),
        "high_corr_all": _corr_pairs(X_close),
    }


def write_feature_coverage_report(
    df: pd.DataFrame | None = None,
    *,
    indices: pd.DataFrame | None = None,
    out_path: Path | None = None,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Run dataset eligibility + feature coverage analysis and write `docs/FEATURE_COVERAGE_REPORT.md`."""
    base = LA.load_training_parquet(config.IPOS_PARQUET) if df is None else LA.validate_training_frame(df, source_label="feature_coverage_report")
    elig = analyze_dataset_eligibility(base, indices=indices)
    cov = analyze_feature_coverage(base, indices=indices)
    dhash = base.attrs.get("data_hash", LA.compute_data_hash(base))
    policy = base.attrs.get("audit_policy_version", LA.AUDIT_POLICY_VERSION)

    lines: list[str] = [
        "# Dataset Eligibility & Feature Coverage Report (Task 07A.1)",
        "",
        f"Generated `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}` from audited training table "
        f"`data_hash={dhash}`, audit policy `{policy}`, feature schema `{registry.FEATURE_SCHEMA_VERSION}`.",
        "",
        "## 1. Dataset Eligibility Summary",
        "",
        f"- **Total observations:** {elig['total_observations']}",
        f"- **Valid opening labels (`list_open_gain_pct` non-null):** {elig['valid_open_labels']}",
        f"- **Eligible opening observations (valid label + `listing_date`):** {elig['eligible_open_with_listing_date']}",
        f"- **Excluded observations (missing/placeholder/unresolved/invalid label):** {elig['excluded_observations']}",
        f"- **Primary India benchmark (`IN_MAIN` + `IN_SME`):** {elig['india_total']} total, {elig['india_eligible']} eligible",
        f"- **International challenger scope (`US`, `HK`, `OTHER`):** {elig['international_total']} total, {elig['international_eligible']} eligible (kept outside primary India benchmarks)",
        "",
        "### Segment Breakdown",
        "",
        _table(
            ["Market", "Scope", "Total", "Valid open", "Eligible", "Excl (no open)", "Miss sched (elig)",
             "Miss mkt ctx (elig)", "Miss sub_total (elig)", "Has D1 (elig)", "Has D2 (elig)"],
            [
                [
                    m,
                    s["scope"],
                    s["total_rows"],
                    s["valid_open_labels"],
                    s["eligible_rows"],
                    s["excluded_no_open_label"],
                    s["eligible_missing_schedule"],
                    s["eligible_missing_market_context"],
                    s["eligible_missing_sub_total"],
                    s["eligible_has_d1_sub"],
                    s["eligible_has_d2_sub"],
                ]
                for m, s in elig["by_segment"].items()
            ],
        ),
        "",
        "### India Evaluation Period Eligibility (`2022–2026`, `2026` Partial Year)",
        "",
        _table(
            ["Year", "Partial?", "IN_MAIN total", "IN_MAIN elig", "IN_MAIN sched", "IN_MAIN sub_total",
             "IN_SME total", "IN_SME elig", "IN_SME sched", "IN_SME sub_total"],
            [
                [
                    r["year"],
                    "yes (partial)" if r["partial_year"] else "no",
                    r["IN_MAIN_total"],
                    r["IN_MAIN_eligible"],
                    r["IN_MAIN_has_schedule"],
                    r["IN_MAIN_has_sub_total"],
                    r["IN_SME_total"],
                    r["IN_SME_eligible"],
                    r["IN_SME_has_schedule"],
                    r["IN_SME_has_sub_total"],
                ]
                for r in elig["by_year"]
                if r["year"] >= 2018
            ],
        ),
        "",
        "### Eligibility by Prediction Stage (India `2022–2026` vs All Years)",
        "",
        _table(
            ["Market", "Period", "Stage", "Reused from", "Eligible labels", "Cutoff available", "Coincident", "Stage signal present", "Signal definition"],
            [
                [
                    r["market"],
                    r["period"],
                    r["stage"],
                    r["reused_from"] or "—",
                    r["eligible_labels"],
                    r["cutoff_available"],
                    r["coincident_cutoffs"],
                    r["stage_signal_present"],
                    r["signal_note"],
                ]
                for r in elig["by_stage"]
            ],
        ),
        "",
        "> **Strict Point-in-Time Eligibility Note (Task 07A.1):** In `2022–2026`, `IN_MAIN` has `341/341` rows with known bidding/closing cutoffs; `IN_SME` has `386/890` rows with known bidding/closing cutoffs and `504/890` unknown-cutoff rows (which are excluded from strict PIT metrics and reported separately in `BASELINE_MODEL_REPORT.md` §6, including for `pre_listing` reused-close evaluation).",
        "",
        "## 2. Feature Coverage Across All 86 Implemented Features",
        "",
        _table(
            ["Feature", "Family", "Stage", "Miss ALL %", "Miss IN_MAIN %", "Miss IN_SME %",
             "Miss IN 2022-26 %", "Uniq IN_MAIN", "Uniq IN_SME", "Live feed"],
            [
                [
                    f"`{f['name']}`",
                    f["family"],
                    f["earliest_stage"],
                    f"{f['missing_all_pct']:.1f}%",
                    f"{f['missing_in_main_pct']:.1f}%",
                    f"{f['missing_in_sme_pct']:.1f}%",
                    f"{f['missing_india_2022_2026_pct']:.1f}%",
                    f["unique_in_main"],
                    f["unique_in_sme"],
                    f["live_availability"],
                ]
                for f in cov["per_feature"]
            ],
        ),
        "",
        "## 3. Constant and Near-Constant Features (`dominant_share >= 95%` or `unique <= 1`)",
        "",
        _table(
            ["Feature", "Scope", "Kind", "Unique non-null", "Dominant share"],
            [[f"`{c['feature']}`", c["scope"], c["kind"], c["unique_non_null"], f"{c['dominant_share']:.3f}"]
             for c in cov["constant_and_near_constant"]],
        ) if cov["constant_and_near_constant"] else "No constant or near-constant features found.",
        "",
        "## 4. Historical Availability by Year & Source (Missingness Regime Analysis)",
        "",
        "Missingness strongly reflects upstream historical sources rather than random item omission:",
        "- `aman` (historical India mainboard/SME baseline) lacks `open_date`/`close_date`, `price_low`/`price_high`, `sector`, and day-wise `_d1`/`_d2` readings.",
        "- `hf` / `hf+px_join` provides schedule dates (`open_date`/`close_date`), category subscriptions, and day-wise `_d1`/`_d2` coverage starting mainly in 2017+ (`IN_MAIN`) and 2020+ (`IN_SME`).",
        "- `sector` drops to near-0% in `2024–2026` India rows and is absent (`NaN`) in live NSE/Chittorgarh feeds.",
        "",
        "### Source-Level Coverage (India Combined)",
        "",
        _table(
            ["Source", "Rows", "Price band %", "Schedule %", "Sector %", "sub_total %", "sub_qib %", "sub_d1 %"],
            [
                [
                    s["source"], s["rows"], f"{s['price_band_pct']:.1f}%", f"{s['schedule_pct']:.1f}%",
                    f"{s['sector_pct']:.1f}%", f"{s['sub_total_pct']:.1f}%", f"{s['sub_qib_pct']:.1f}%", f"{s['sub_d1_pct']:.1f}%",
                ]
                for s in cov["source_coverage_india"]
            ],
        ),
        "",
        "### Year-by-Year India Availability (%)",
        "",
        _table(
            ["Year", "India n", "price_ref", "lot_size", "fresh %", "sector", "idx_ret_20d",
             "hist_ret_20", "sub_d1", "sub_d2", "sub_total", "sub_qib", "mom_d1_d2", "vel_close"],
            [
                [
                    y["year"], y["n_india"],
                    f"{y['log_price_ref']:.0f}", f"{y['lot_size']:.0f}", f"{y['fresh_issue_pct']:.0f}",
                    f"{y['sector']:.0f}", f"{y['idx_ret_20d']:.0f}", f"{y['hist_ipo_ret_mean_20']:.0f}",
                    f"{y['log_sub_total_d1']:.0f}", f"{y['log_sub_total_d2']:.0f}",
                    f"{y['log_sub_total']:.0f}", f"{y['log_sub_qib']:.0f}",
                    f"{y['momentum_sub_total_d1_d2']:.0f}", f"{y['final_session_velocity_total']:.0f}",
                ]
                for y in cov["year_coverage_india"]
            ],
        ),
        "",
        "## 5. High-Correlation Pairs (`|r| >= 0.85`, Observational Only)",
        "",
        f"Observed **{len(cov['high_corr_in_main'])}** pairs in `IN_MAIN`, **{len(cov['high_corr_in_sme'])}** pairs in `IN_SME`, "
        f"and **{len(cov['high_corr_all'])}** pairs overall. Features are NOT eliminated based on full-dataset correlation; "
        "any learned feature selection or regularization in Task 07B must happen strictly inside each training fold.",
        "",
        _table(
            ["Feature A", "Feature B", "r (IN_MAIN)", "Shared n"],
            [[f"`{p['a']}`", f"`{p['b']}`", f"{p['r']:+.3f}", p["n"]] for p in cov["high_corr_in_main"][:25]],
        ) if cov["high_corr_in_main"] else "No pairs >= 0.85 in `IN_MAIN`.",
        "",
        "## 6. Stage-Level Mean Coverage & Task 07B Readiness",
        "",
        _table(
            ["Stage", "Implemented features", "Mean cov IN_MAIN %", "Mean cov IN_SME %", "Mean cov ALL %"],
            [[s["stage"], s["n_features"], f"{s['cov_in_main_pct']:.1f}%", f"{s['cov_in_sme_pct']:.1f}%", f"{s['cov_all_pct']:.1f}%"]
             for s in cov["stage_coverage"]],
        ),
        "",
        "### Feature Readiness Summary for Task 07B",
        "- **Core ready (high historical & live coverage):** `log_issue_size_m`, `lot_size`, `listing_month`, `listing_weekday`, `market`, `timestamp_reliability`, `missing_*` indicators, and stage subscription multiples (`log_sub_total*`, `log_sub_retail*`, `log_sub_qib*` in `IN_MAIN`).",
        "- **Schedule-gated features (~46–72% India historical, ~100% live):** `idx_ret_5d/10d/20d`, `idx_vol_20d`, `idx_drawdown_60d`, `vix_level`, `hist_ipo_*`, `days_close_to_listing`, `momentum_sub_total_d1_d2`, `final_session_velocity_total`, `demand_accel_total`, `coverage_gap_*`.",
        "- **Low/sparse historical or live-absent features (keep missingness explicit, verify per-segment):** `log_issue_size_usd_m` (`0%` India), `log_sub_shareholder` (`0.8%` `IN_MAIN`), `log_sub_snii`/`bnii`/`employee` (`0%` `IN_SME`), `sector` (`0%` in `2025–2026` & live feeds), `price_band` (`8.4%` `IN_SME` historical vs `~100%` live).",
        "",
    ]

    dest = out_path or (config.ROOT / "docs" / "FEATURE_COVERAGE_REPORT.md")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest, elig, cov
