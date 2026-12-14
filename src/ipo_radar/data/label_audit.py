"""Label reconstruction, verification, quarantine, aggregate audit, and sensitivity analysis.

Keeps disputed rows and unverified placeholder zeros out of primary training labels (`list_open_gain_pct = NaN`),
retains verified flat listings (`100 * (listing_open / final_offer_price - 1) == 0.0`), and records aggregate counts
by year, segment, and reason plus sensitivity comparisons.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Sequence
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ipo_radar.schema import ALL_COLS, MARKETS

AUDIT_POLICY_VERSION = "task04.1-v2"
DATASET_SCHEMA_VERSION = 2
AUDITED_IPOS_FILENAME = "ipos.audited-v2.parquet"
DATASET_MANIFEST_FILENAME = "dataset_manifest.json"
META_POLICY_VERSION = b"ipo_radar_audit_policy_version"
META_SCHEMA_VERSION = b"ipo_radar_dataset_schema_version"
META_DATASET_VERSION = b"ipo_radar_dataset_version"
META_DATA_HASH = b"ipo_radar_data_hash"
META_AUDITED_AT = b"ipo_radar_audited_at_utc"
META_RAW_AVAILABLE = b"ipo_radar_raw_inputs_available"
META_GMP_RETIRED = b"ipo_radar_gmp_retired"
META_SOURCE_SHA256 = b"ipo_radar_source_sha256"

EXCHANGE_PRIORITY = ("NSE", "BSE", "MCX-SX")
EXCHANGE_PRIMARY_RULE = (
    "Prefer NSE whenever NSE appears in resolved exchange tokens (including dual-listed BSE,NSE); "
    "use BSE only for BSE-exclusive issues."
)


class TrainingInputError(ValueError):
    """Raised when training, evaluation, search, or Kaggle inputs are unaudited or incompatible."""


STATUS_VALID_NONZERO = "valid_nonzero"
STATUS_VERIFIED_FLAT = "verified_flat"
STATUS_PLACEHOLDER_ZERO = "placeholder_zero"
STATUS_MISSING_PRICE = "missing_price"
STATUS_INVALID_DENOMINATOR = "invalid_denominator"
STATUS_DUPLICATE = "duplicate"
STATUS_DISPUTED = "disputed"
STATUS_UNRESOLVED = "unresolved"

AUDIT_REASONS = (
    STATUS_VALID_NONZERO,
    STATUS_VERIFIED_FLAT,
    STATUS_PLACEHOLDER_ZERO,
    STATUS_MISSING_PRICE,
    STATUS_INVALID_DENOMINATOR,
    STATUS_DUPLICATE,
    STATUS_DISPUTED,
    STATUS_UNRESOLVED,
)

DISALLOWED_OPEN_LABEL_STATUSES = frozenset({
    STATUS_DISPUTED,
    STATUS_UNRESOLVED,
    STATUS_PLACEHOLDER_ZERO,
    STATUS_DUPLICATE,
    STATUS_MISSING_PRICE,
    STATUS_INVALID_DENOMINATOR,
})


def valid_open_label_mask(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return `(valid_mask, disputed_or_unverified_mask)` excluding disputed/unverified audit rows."""
    n = len(df)
    bad = np.zeros(n, dtype=bool)
    if n == 0:
        return ~bad, bad
    if "is_disputed" in df.columns:
        disp = df["is_disputed"].map(
            lambda v: bool(v) if v is not None and not (isinstance(v, float) and math.isnan(v)) else False
        )
        bad |= disp.to_numpy(dtype=bool)
    if "open_label_status" in df.columns:
        st_bad = df["open_label_status"].map(
            lambda s: (
                s is not None
                and not (isinstance(s, float) and math.isnan(s))
                and str(s) in DISALLOWED_OPEN_LABEL_STATUSES
            )
        )
        bad |= st_bad.to_numpy(dtype=bool)
    return ~bad, bad

OPEN_AUDIT_COLS = [
    "ipo_id", "market", "listing_date", "listing_year", "exchange", "selected_exchange",
    "source", "issue_price", "px_open", "reconstructed_open_gain_pct",
    "open_label_status", "open_label_reason", "is_disputed", "n_open_sources",
]

QUARANTINE_COLS = [
    "ipo_id", "market", "listing_date", "exchange", "selected_exchange",
    "open_label_status", "open_label_reason", "issue_price", "px_open",
    "reconstructed_open_gain_pct", "candidate_open_gain_pct", "candidate_values", "source",
]



def normalize_exchange_tokens(exchange: object) -> tuple[str, ...]:
    """Return normalized exchange tokens (preserving order in EXCHANGE_PRIORITY first, then any extras)."""
    if exchange is None or (isinstance(exchange, float) and math.isnan(exchange)) or pd.isna(exchange):
        return ()
    raw = [t.strip().upper().replace("SME", "").strip() for t in str(exchange).replace("/", ",").split(",")]
    found = {t for t in raw if t}
    ordered = [ex for ex in EXCHANGE_PRIORITY if ex in found]
    extras = sorted(found - set(EXCHANGE_PRIORITY))
    return tuple(ordered + extras)


def select_primary_exchange(
    issue_exchange: object,
    candidate_exchanges: Sequence[object] = (),
) -> tuple[str, str]:
    """Pick the primary listing-price exchange deterministically before cross-source price comparison."""
    tokens = normalize_exchange_tokens(issue_exchange)
    for ex in EXCHANGE_PRIORITY:
        if ex in tokens:
            return ex, "issue_exchange_priority"
    if tokens:
        return tokens[0], "issue_exchange_fallback"

    valid_candidates = {
        tok
        for cand in candidate_exchanges
        for tok in normalize_exchange_tokens(cand)
        if tok in EXCHANGE_PRIORITY
    }
    if len(valid_candidates) == 1:
        return next(iter(valid_candidates)), "candidate_unique"
    if len(valid_candidates) > 1:
        return "", "exchange_conflict"
    return "", "exchange_unknown"


def _finite_float(val: object) -> float | None:
    if val is None or val is pd.NA or val is pd.NaT:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def reconstruct_opening_return(listing_open: object, final_offer_price: object) -> tuple[float | None, str]:
    """Compute `100 * (listing_open / final_offer_price - 1)` without rounding away small price ticks.

    Returns (return_pct, category) where category is one of:
    'invalid_denominator', 'missing_price', 'invalid_return', 'flat', 'nonzero'.
    """
    offer = _finite_float(final_offer_price)
    if offer is None or offer <= 0.0:
        return None, STATUS_INVALID_DENOMINATOR
    px_open = _finite_float(listing_open)
    if px_open is None or px_open <= 0.0:
        return None, STATUS_MISSING_PRICE
    if px_open == offer:
        return 0.0, "flat"
    gain = float((Decimal(repr(px_open)) / Decimal(repr(offer)) - Decimal(1)) * Decimal(100))
    if gain < -100.0:
        return None, "invalid_return"
    if gain == 0.0:
        return 0.0, "flat"
    return gain, "nonzero"


def empty_audit_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=OPEN_AUDIT_COLS)


def empty_quarantine_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=QUARANTINE_COLS)


def _cohort_metrics(series: pd.Series) -> dict[str, Any]:
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    n = int(len(vals))
    if n == 0:
        return {
            "n": 0, "median_pp": None, "mean_pp": None,
            "mae_vs_median_pp": None, "pct_exact_zero": None, "pct_above_zero": None,
        }
    med = float(np.median(vals))
    return {
        "n": n,
        "median_pp": round(med, 4),
        "mean_pp": round(float(np.mean(vals)), 4),
        "mae_vs_median_pp": round(float(np.mean(np.abs(vals - med))), 4),
        "pct_exact_zero": round(float((vals == 0.0).mean() * 100.0), 4),
        "pct_above_zero": round(float((vals > 0.0).mean() * 100.0), 4),
    }


def compute_sensitivity(
    df: pd.DataFrame,
    *,
    candidate_gain: pd.Series | None = None,
    disputed_mask: pd.Series | None = None,
    placeholder_mask: pd.Series | None = None,
    unresolved_mask: pd.Series | None = None,
) -> dict[str, Any]:
    """Compare label cohorts overall and per segment without running heavy model training."""
    primary = pd.to_numeric(df["list_open_gain_pct"], errors="coerce")
    cand = (
        pd.to_numeric(candidate_gain, errors="coerce")
        if candidate_gain is not None
        else pd.Series(np.nan, index=df.index, dtype="float64")
    )
    disp = disputed_mask.fillna(False) if disputed_mask is not None else pd.Series(False, index=df.index)
    plac = placeholder_mask.fillna(False) if placeholder_mask is not None else pd.Series(False, index=df.index)
    unres = unresolved_mask.fillna(False) if unresolved_mask is not None else pd.Series(False, index=df.index)

    strict_zero_blanked = primary.mask(primary == 0.0)
    with_unresolved_candidates = primary.where(primary.notna(), cand.where(~disp & ~plac & unres & cand.notna()))
    with_all_candidates = primary.where(
        primary.notna(), cand.where((disp | plac | unres) & cand.notna()),
    )

    def _for_subset(mask: pd.Series) -> dict[str, Any]:
        return {
            "primary_clean": _cohort_metrics(primary[mask]),
            "strict_zero_blanked": _cohort_metrics(strict_zero_blanked[mask]),
            "with_unresolved_candidates": _cohort_metrics(with_unresolved_candidates[mask]),
            "with_disputed_and_unverified": _cohort_metrics(with_all_candidates[mask]),
        }

    out: dict[str, Any] = {"overall": _for_subset(pd.Series(True, index=df.index))}
    segments = [m for m in MARKETS if (df["market"] == m).any()]
    out["by_segment"] = {m: _for_subset(df["market"] == m) for m in segments}
    return out


def _status_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = {r: 0 for r in AUDIT_REASONS}
    if "open_label_status" in frame.columns and len(frame):
        vc = frame["open_label_status"].value_counts().to_dict()
        for k, v in vc.items():
            counts[str(k)] = int(v)
    return counts


def _group_audit_row(
    key_name: str,
    key_val: object,
    sub: pd.DataFrame,
    before_open_non_null: int,
    before_open_zero: int,
    after_open_non_null: int,
    after_open_zero: int,
) -> dict[str, Any]:
    counts = _status_counts(sub)
    row: dict[str, Any] = {
        key_name: key_val,
        "rows": int(len(sub)),
        "before_open_non_null": int(before_open_non_null),
        "before_open_exact_zero": int(before_open_zero),
        "after_open_non_null": int(after_open_non_null),
        "after_open_verified_flat": int(after_open_zero),
    }
    row.update(counts)
    return row


def aggregate_label_audit(
    audit_df: pd.DataFrame,
    *,
    before_open: pd.Series,
    after_open: pd.Series,
    duplicates_dropped: int = 0,
    secondary_exchange_excluded: int = 0,
    raw_inputs_available: bool = True,
    candidate_open: pd.Series | None = None,
    sensitivity_df: pd.DataFrame | None = None,
    notes: Sequence[str] = (),
) -> dict[str, Any]:
    """Assemble reproducible aggregate counts by segment, year, reason, before/after, and sensitivity."""
    work = audit_df.copy()
    if "listing_year" not in work.columns:
        ld = pd.to_datetime(work.get("listing_date"), errors="coerce")
        work["listing_year"] = ld.dt.year.astype("Int64")

    b_num = pd.to_numeric(before_open, errors="coerce")
    a_num = pd.to_numeric(after_open, errors="coerce")
    work["_before_non_null"] = b_num.notna().to_numpy()
    work["_before_zero"] = (b_num == 0.0).to_numpy()
    work["_after_non_null"] = a_num.notna().to_numpy()
    work["_after_zero"] = (a_num == 0.0).to_numpy()

    counts = _status_counts(work)
    counts[STATUS_DUPLICATE] = counts.get(STATUS_DUPLICATE, 0) + int(duplicates_dropped)

    reason_detail: dict[str, int] = {}
    if "open_label_reason" in work.columns and len(work):
        reason_detail = {str(k): int(v) for k, v in work["open_label_reason"].dropna().value_counts().items()}

    by_segment = []
    for m in [m for m in MARKETS if (work["market"] == m).any()]:
        sub = work[work["market"] == m]
        by_segment.append(_group_audit_row(
            "segment", m, sub,
            int(sub["_before_non_null"].sum()), int(sub["_before_zero"].sum()),
            int(sub["_after_non_null"].sum()), int(sub["_after_zero"].sum()),
        ))

    by_year = []
    yrs = sorted({int(y) for y in work["listing_year"].dropna().tolist()})
    for y in yrs:
        sub = work[work["listing_year"] == y]
        by_year.append(_group_audit_row(
            "year", y, sub,
            int(sub["_before_non_null"].sum()), int(sub["_before_zero"].sum()),
            int(sub["_after_non_null"].sum()), int(sub["_after_zero"].sum()),
        ))
    if work["listing_year"].isna().any():
        sub = work[work["listing_year"].isna()]
        by_year.append(_group_audit_row(
            "year", "unknown", sub,
            int(sub["_before_non_null"].sum()), int(sub["_before_zero"].sum()),
            int(sub["_after_non_null"].sum()), int(sub["_after_zero"].sum()),
        ))

    if sensitivity_df is None:
        sens_frame = pd.DataFrame({
            "market": work["market"],
            "list_open_gain_pct": a_num.to_numpy(),
        }, index=work.index)
    else:
        sens_frame = sensitivity_df

    cand_series = candidate_open if candidate_open is not None else b_num
    status_s = work["open_label_status"].astype("string") if len(work) else pd.Series(dtype="string")
    sensitivity = compute_sensitivity(
        sens_frame,
        candidate_gain=cand_series,
        disputed_mask=(status_s == STATUS_DISPUTED),
        placeholder_mask=(status_s == STATUS_PLACEHOLDER_ZERO),
        unresolved_mask=(status_s == STATUS_UNRESOLVED),
    )

    summary = {
        "rows_audited": int(len(work)),
        "before_open_non_null": int(work["_before_non_null"].sum()),
        "before_open_exact_zero": int(work["_before_zero"].sum()),
        "after_open_non_null": int(work["_after_non_null"].sum()),
        "after_open_verified_flat": int(work["_after_zero"].sum()),
        "duplicates_dropped": int(duplicates_dropped),
        "secondary_exchange_excluded": int(secondary_exchange_excluded),
        "status_counts": counts,
        "reason_counts": dict(sorted(reason_detail.items())),
    }

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "policy": {
            "audit_policy_version": AUDIT_POLICY_VERSION,
            "dataset_schema_version": DATASET_SCHEMA_VERSION,
            "exchange_priority": list(EXCHANGE_PRIORITY),
            "exchange_selection_rule": EXCHANGE_PRIMARY_RULE,
            "reconstruction_formula": "100 * (listing_open / final_offer_price - 1)",
            "raw_inputs_available": bool(raw_inputs_available),
        },
        "summary_before_after": summary,
        "by_segment": by_segment,
        "by_year": by_year,
        "sensitivity": sensitivity,
        "notes": list(notes),
    }


def _classify_existing_zero_row(row: pd.Series, raw_india_available: bool) -> tuple[str, str]:
    """Classify an exact-zero `list_open_gain_pct` row in a pre-built `ipos.parquet` without assuming validity."""
    market = str(row.get("market") or "")
    source = str(row.get("source") or "")
    src_tokens = set(source.split("+")) if source else set()
    has_close = pd.notna(row.get("list_close_gain_pct"))
    close_val = row.get("list_close_gain_pct")
    has_hl = pd.notna(row.get("list_high_gain_pct")) or pd.notna(row.get("list_low_gain_pct"))
    all_zero_bar = (
        has_hl
        and _finite_float(row.get("list_high_gain_pct")) == 0.0
        and _finite_float(row.get("list_low_gain_pct")) == 0.0
        and (not has_close or _finite_float(close_val) == 0.0)
    )

    if market == "US":
        if source == "kaggle:thedevastator":
            return STATUS_PLACEHOLDER_ZERO, "suspected_placeholder_thedevastator_spike"
        return STATUS_UNRESOLVED, "unresolved_us_ohlc_raw_unavailable"

    if market == "HK":
        return STATUS_UNRESOLVED, "unresolved_hk_ohlc_raw_unavailable"

    if market == "IN_MAIN":
        open_sources = sorted(src_tokens & {"hf", "rohan", "thabresh", "balabaskar"})
        if not raw_india_available:
            if len(open_sources) >= 2 and has_hl:
                return STATUS_UNRESOLVED, "unresolved_in_main_multisource_ohlc_raw_unavailable"
            if len(open_sources) >= 2:
                return STATUS_UNRESOLVED, "unresolved_in_main_multisource_no_ohlc_raw_unavailable"
            return STATUS_UNRESOLVED, "unresolved_in_main_single_source_no_ohlc_raw_unavailable"
        return STATUS_UNRESOLVED, "unresolved_pending_raw_exchange_verification"

    if market == "IN_SME":
        open_sources = sorted(src_tokens & {"hf", "aman_sme"})
        if source == "aman_sme" or open_sources == ["aman_sme"]:
            if all_zero_bar or not has_close or _finite_float(close_val) == 0.0:
                return STATUS_PLACEHOLDER_ZERO, "suspected_placeholder_aman_sme_zero_or_no_close"
            return STATUS_PLACEHOLDER_ZERO, "suspected_placeholder_aman_sme_single_source"
        if all_zero_bar:
            return STATUS_PLACEHOLDER_ZERO, "suspected_placeholder_degenerate_all_zero_bar"
        if len(open_sources) >= 2:
            return STATUS_UNRESOLVED, "unresolved_in_sme_multisource_raw_unavailable"
        return STATUS_UNRESOLVED, "unresolved_in_sme_hf_raw_unavailable"

    return STATUS_UNRESOLVED, "unresolved_other_zero"


def audit_processed_ipos(
    ipos_path: Path,
    *,
    raw_india_available: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Audit an existing `ipos.parquet` table, separating exact-zero opening returns without assuming validity."""
    df = pd.read_parquet(ipos_path)
    before_open = pd.to_numeric(df["list_open_gain_pct"], errors="coerce")

    statuses: list[str] = []
    reasons: list[str] = []
    after_open_vals: list[float] = []
    quarantine_rows: list[dict[str, Any]] = []

    seen_ids: set[str] = set()
    dup_count = 0

    for idx, row in df.iterrows():
        ipo_id = str(row.get("ipo_id") or "")
        if ipo_id in seen_ids:
            dup_count += 1
        seen_ids.add(ipo_id)

        issue_px = _finite_float(row.get("issue_price"))
        open_gain = _finite_float(row.get("list_open_gain_pct"))
        exch = str(row.get("exchange") or "") if pd.notna(row.get("exchange")) else ""
        selected_exch, _ = select_primary_exchange(exch)

        if issue_px is None or issue_px <= 0.0:
            st, rsn, cleaned = STATUS_INVALID_DENOMINATOR, "invalid_or_missing_issue_price", np.nan
        elif open_gain is None:
            st, rsn, cleaned = STATUS_MISSING_PRICE, "missing_listing_open", np.nan
        elif open_gain < -100.0:
            st, rsn, cleaned = STATUS_DISPUTED, "gain_below_minus_100", np.nan
        elif open_gain == 0.0:
            st, rsn = _classify_existing_zero_row(row, raw_india_available=raw_india_available)
            cleaned = 0.0 if st == STATUS_VERIFIED_FLAT else np.nan
        else:
            st, rsn, cleaned = STATUS_VALID_NONZERO, "nonzero_open_gain", open_gain

        statuses.append(st)
        reasons.append(rsn)
        after_open_vals.append(cleaned)

        if st in (STATUS_PLACEHOLDER_ZERO, STATUS_DISPUTED, STATUS_UNRESOLVED):
            quarantine_rows.append({
                "ipo_id": ipo_id,
                "market": row.get("market"),
                "listing_date": row.get("listing_date"),
                "exchange": exch,
                "selected_exchange": selected_exch,
                "open_label_status": st,
                "open_label_reason": rsn,
                "issue_price": issue_px,
                "px_open": issue_px if open_gain == 0.0 and issue_px is not None else np.nan,
                "reconstructed_open_gain_pct": np.nan,
                "candidate_open_gain_pct": open_gain,
                "candidate_values": json.dumps({"pre_fix_open_gain_pct": open_gain}),
                "source": row.get("source"),
            })

    ld = pd.to_datetime(df["listing_date"], errors="coerce")
    audit_df = pd.DataFrame({
        "ipo_id": df["ipo_id"].astype("string"),
        "market": df["market"].astype("string"),
        "listing_date": ld,
        "listing_year": ld.dt.year.astype("Int64"),
        "exchange": df["exchange"].astype("string"),
        "selected_exchange": [select_primary_exchange(e)[0] for e in df["exchange"]],
        "source": df["source"].astype("string"),
        "issue_price": pd.to_numeric(df["issue_price"], errors="coerce"),
        "px_open": np.nan,
        "reconstructed_open_gain_pct": pd.Series(after_open_vals, dtype="float64"),
        "open_label_status": pd.Series(statuses, dtype="string"),
        "open_label_reason": pd.Series(reasons, dtype="string"),
        "is_disputed": pd.Series([s in (STATUS_DISPUTED, STATUS_UNRESOLVED) for s in statuses], dtype="bool"),
        "n_open_sources": df["source"].fillna("").astype(str).map(lambda s: len([x for x in s.split("+") if x])),
    })

    after_open = pd.Series(after_open_vals, index=df.index, dtype="float64")
    notes = [
        "Audited pre-Task-04 processed table (`data/processed/ipos.parquet`, 4,933 rows, matching the pre-zero-fix snapshot with 389 blanked opening returns).",
        "Reproduce via `.venv/bin/python -m ipo_radar.data.label_audit --out-md docs/LABEL_AUDIT.md` (or `--out-json` / `--out-quarantine`).",
    ]
    if not raw_india_available:
        notes.append(
            "Raw historical HuggingFace workbooks and Kaggle source archives are absent in this checkout; "
            "per-source raw px_open prices could not be re-read, so non-placeholder 0.0% candidates remain marked "
            "'unresolved' rather than promoted to 'verified_flat'."
        )

    audit_summary = aggregate_label_audit(
        audit_df,
        before_open=before_open,
        after_open=after_open,
        duplicates_dropped=dup_count,
        raw_inputs_available=raw_india_available,
        candidate_open=before_open,
        sensitivity_df=df[["market"]].assign(list_open_gain_pct=after_open),
        notes=notes,
    )
    quarantine_df = pd.DataFrame(quarantine_rows, columns=QUARANTINE_COLS) if quarantine_rows else empty_quarantine_frame()
    return audit_summary, audit_df, quarantine_df


def _md_table(headers: list[str], rows: list[list[object]]) -> str:
    if not rows:
        return "_No rows._"
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _fmt_num(val: object, digits: int = 2) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "n/a"
    if isinstance(val, int):
        return str(val)
    return f"{float(val):.{digits}f}"


def render_label_audit_markdown(audit: dict[str, Any], *, title: str = "# Training Label Audit (Task 04)") -> str:
    """Format an aggregate label audit dict into a reproducible Markdown report."""
    s = audit["summary_before_after"]
    st = s["status_counts"]
    lines = [
        title, "",
        f"Generated {audit['generated_at_utc']}. Aggregate counts only (no raw payloads or private paths).", "",
        "## 1. Exchange Selection, Source Priority, and Zero Policy", "",
        f"- **Audit policy version:** `{audit['policy'].get('audit_policy_version', AUDIT_POLICY_VERSION)}` (dataset schema `v{audit['policy'].get('dataset_schema_version', DATASET_SCHEMA_VERSION)}`)",
        f"- **Exchange selection priority:** `{' > '.join(audit['policy']['exchange_priority'])}` — {audit['policy']['exchange_selection_rule']}",
        f"- **Reconstruction formula:** `{audit['policy']['reconstruction_formula']}`",
        "- **Zero & dispute policy:** Verified flat listings (`open == offer > 0` confirmed by primary-exchange OHLC or multi-source agreement) are retained as `0.0%`; unverified placeholder zeros, invalid denominators, missing prices, duplicates, and unresolved conflicts are separated (`list_open_gain_pct = NaN` in primary training) and quarantined.",
        f"- **Raw historical archives present locally:** `{'yes' if audit['policy']['raw_inputs_available'] else 'no'}`",
        "",
        "## 2. Before / After Summary", "",
    ]
    summary_rows = [
        ["Rows audited", s["rows_audited"]],
        ["Before: non-null `list_open_gain_pct`", s["before_open_non_null"]],
        ["Before: exact `0.0` `list_open_gain_pct`", s["before_open_exact_zero"]],
        ["After (primary clean): non-null `list_open_gain_pct`", s["after_open_non_null"]],
        ["After (primary clean): verified flat `0.0` kept", s["after_open_verified_flat"]],
        ["Retained non-zero valid labels", st.get(STATUS_VALID_NONZERO, 0)],
        ["Separated: placeholder zero", st.get(STATUS_PLACEHOLDER_ZERO, 0)],
        ["Separated: missing listing open price", st.get(STATUS_MISSING_PRICE, 0)],
        ["Separated: invalid/missing denominator (`issue_price <= 0`)", st.get(STATUS_INVALID_DENOMINATOR, 0)],
        ["Separated: duplicates dropped", s["duplicates_dropped"]],
        ["Quarantined: disputed / conflict / impossible", st.get(STATUS_DISPUTED, 0)],
        ["Quarantined: unresolved (raw evidence unavailable)", st.get(STATUS_UNRESOLVED, 0)],
        ["Secondary exchange quotes excluded before comparison", s["secondary_exchange_excluded"]],
    ]
    lines += [_md_table(["Metric", "Count"], summary_rows), ""]

    lines += ["## 3. Aggregate Breakdown by Segment", ""]
    seg_rows = [
        [
            r["segment"], r["rows"], r["before_open_non_null"], r["before_open_exact_zero"],
            r["after_open_non_null"], r["after_open_verified_flat"],
            r.get(STATUS_PLACEHOLDER_ZERO, 0), r.get(STATUS_MISSING_PRICE, 0),
            r.get(STATUS_INVALID_DENOMINATOR, 0), r.get(STATUS_DISPUTED, 0), r.get(STATUS_UNRESOLVED, 0),
        ]
        for r in audit["by_segment"]
    ]
    lines += [_md_table(
        ["Segment", "Rows", "Before open", "Before exact 0", "After clean", "Verified 0 kept",
         "Placeholder 0", "Missing price", "Invalid denom", "Disputed", "Unresolved"],
        seg_rows,
    ), ""]

    lines += ["## 4. Aggregate Breakdown by Listing Year", ""]
    yr_rows = [
        [
            r["year"], r["rows"], r["before_open_non_null"], r["before_open_exact_zero"],
            r["after_open_non_null"], r["after_open_verified_flat"],
            r.get(STATUS_PLACEHOLDER_ZERO, 0), r.get(STATUS_MISSING_PRICE, 0),
            r.get(STATUS_DISPUTED, 0), r.get(STATUS_UNRESOLVED, 0),
        ]
        for r in audit["by_year"]
    ]
    lines += [_md_table(
        ["Year", "Rows", "Before open", "Before exact 0", "After clean", "Verified 0 kept",
         "Placeholder 0", "Missing price", "Disputed", "Unresolved"],
        yr_rows,
    ), ""]

    lines += ["## 5. Aggregate Counts by Reason", ""]
    reason_rows = [[k, v] for k, v in s["reason_counts"].items()]
    lines += [_md_table(["Reason", "Count"], reason_rows), ""]

    lines += ["## 6. Sensitivity Comparison (Primary Clean vs With Disputed/Unverified)", ""]
    sens = audit["sensitivity"]
    sens_rows = []
    for scope_label, block in [("ALL", sens["overall"]), *[(k, v) for k, v in sens["by_segment"].items()]]:
        p = block["primary_clean"]
        sz = block["strict_zero_blanked"]
        nu = block["with_unresolved_candidates"]
        wd = block["with_disputed_and_unverified"]
        sens_rows.append([
            scope_label,
            p["n"], _fmt_num(p["median_pp"]), _fmt_num(p["mae_vs_median_pp"]), _fmt_num(p["pct_exact_zero"]),
            sz["n"], _fmt_num(sz["mae_vs_median_pp"]),
            nu["n"], _fmt_num(nu["median_pp"]), _fmt_num(nu["mae_vs_median_pp"]),
            wd["n"], _fmt_num(wd["median_pp"]), _fmt_num(wd["mae_vs_median_pp"]), _fmt_num(wd["pct_exact_zero"]),
        ])
    lines += [_md_table(
        ["Scope", "Primary n", "Primary med", "Primary MAE", "Primary %0",
         "Strict-0-blanked n", "Strict MAE",
         "With unresolved n", "Unres med", "Unres MAE",
         "With disputed/unverified n", "All med", "All MAE", "All %0"],
        sens_rows,
    ), ""]

    if audit["notes"]:
        lines += ["## 7. Evidence Gaps and Notes", ""]
        lines += [f"- {n}" for n in audit["notes"]]
        lines.append("")
    return "\n".join(lines)


# ---- audited training dataset materialization & validation ------------------------------------------

_QUARANTINED_STATUSES = frozenset({STATUS_DISPUTED, STATUS_PLACEHOLDER_ZERO, STATUS_UNRESOLVED})


def compute_data_hash(df: pd.DataFrame) -> str:
    """Eight hex characters identifying a training DataFrame deterministically."""
    digest = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return digest.hexdigest()[:8]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_bytes(path: Path, write_fn) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp-{os.getpid()}-{path.name}")
    try:
        write_fn(tmp)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def validate_training_frame(
    df: pd.DataFrame,
    *,
    source_label: str = "training input",
    quarantine_ids: set[str] | frozenset[str] | None = None,
) -> pd.DataFrame:
    """Validate that a training/evaluation DataFrame is GMP-free and has no disputed/invalid primary labels."""
    if not isinstance(df, pd.DataFrame):
        raise TrainingInputError(f"{source_label} must be a pandas DataFrame, got {type(df).__name__}")

    gmp_cols = [str(c) for c in df.columns if "gmp" in str(c).lower()]
    if gmp_cols:
        raise TrainingInputError(
            f"{source_label} contains retired GMP column(s) {gmp_cols}; rebuild or materialize an audited "
            "GMP-free dataset before training/evaluation"
        )

    required = ("ipo_id", "market", "listing_date", "issue_price", "list_open_gain_pct", "list_close_gain_pct")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise TrainingInputError(
            f"{source_label} is missing required column(s) {missing}; rebuild the dataset with `ipo data build`"
        )

    attr_policy = df.attrs.get("audit_policy_version")
    if attr_policy is not None and str(attr_policy) != AUDIT_POLICY_VERSION:
        raise TrainingInputError(
            f"{source_label} uses incompatible audit policy {attr_policy!r} (expected {AUDIT_POLICY_VERSION!r}); "
            "regenerate the audited dataset"
        )

    open_vals = pd.to_numeric(df["list_open_gain_pct"], errors="coerce")
    has_open = open_vals.notna()
    if has_open.any():
        bad_gain = has_open & (open_vals < -100.0)
        if bad_gain.any():
            raise TrainingInputError(
                f"{source_label} has {int(bad_gain.sum())} row(s) with impossible list_open_gain_pct < -100%"
            )
        issue_px = pd.to_numeric(df["issue_price"], errors="coerce")
        bad_denom = has_open & (issue_px.isna() | (issue_px <= 0.0))
        if bad_denom.any():
            raise TrainingInputError(
                f"{source_label} has {int(bad_denom.sum())} row(s) with non-null list_open_gain_pct and "
                "missing/non-positive issue_price"
            )

    for status_col in ("_open_label_status", "open_label_status"):
        if status_col in df.columns:
            bad_status = df[status_col].astype("string").isin(list(_QUARANTINED_STATUSES)) & has_open
            if bad_status.any():
                raise TrainingInputError(
                    f"{source_label} contains {int(bad_status.sum())} disputed/placeholder/unresolved row(s) "
                    "with non-null list_open_gain_pct; exclude quarantined labels before training"
                )
    if "is_disputed" in df.columns:
        disp_col = df["is_disputed"].fillna(False).astype(bool) & has_open
        if disp_col.any():
            raise TrainingInputError(
                f"{source_label} contains {int(disp_col.sum())} disputed row(s) with non-null list_open_gain_pct"
            )

    q_ids = set(quarantine_ids or ())
    attr_q = df.attrs.get("quarantined_ids")
    if attr_q:
        q_ids.update(str(x) for x in attr_q)
    if q_ids and has_open.any():
        overlap = df.loc[has_open, "ipo_id"].astype(str).isin(q_ids)
        if overlap.any():
            raise TrainingInputError(
                f"{source_label} contains {int(overlap.sum())} quarantined ipo_id(s) with non-null "
                "list_open_gain_pct; exclude quarantined labels before training"
            )
    return df


def read_parquet_audit_metadata(path: Path) -> dict[str, str]:
    """Decode `ipo_radar_*` Arrow schema metadata from a Parquet file without loading rows."""
    schema = pq.read_schema(path)
    meta = schema.metadata or {}
    out: dict[str, str] = {}
    for k, v in meta.items():
        if k.startswith(b"ipo_radar_"):
            out[k.decode("utf-8")] = v.decode("utf-8")
    return out


def validate_training_parquet(path: Path, *, check_manifest: bool = True) -> dict[str, Any]:
    """Validate an on-disk Parquet training input for audit policy, GMP retirement, and manifest consistency."""
    path = Path(path)
    if not path.is_file():
        raise TrainingInputError(
            f"training dataset missing at {path}; run `ipo data build` or generate the audited dataset"
        )

    try:
        schema = pq.read_schema(path)
    except Exception as exc:
        raise TrainingInputError(f"cannot read Parquet schema at {path}: {exc}") from exc

    col_names = list(schema.names)
    gmp_cols = [c for c in col_names if "gmp" in c.lower()]
    if gmp_cols:
        raise TrainingInputError(
            f"training input {path} is incompatible (contains retired GMP column(s) {gmp_cols}); "
            "generate or point to an audited GMP-free v2 dataset"
        )

    missing_cols = [c for c in ALL_COLS if c not in col_names]
    if missing_cols:
        raise TrainingInputError(
            f"training input {path} is missing expected v2 column(s) {missing_cols}; "
            "rebuild with `ipo data build` or materialize the audited dataset"
        )

    raw_meta = schema.metadata or {}
    policy = raw_meta.get(META_POLICY_VERSION, b"").decode("utf-8")
    if not policy:
        raise TrainingInputError(
            f"training input {path} is unaudited (missing {META_POLICY_VERSION.decode()} metadata); "
            "materialize a versioned audited dataset with `python -m ipo_radar.data.label_audit --materialize`"
        )
    if policy != AUDIT_POLICY_VERSION:
        raise TrainingInputError(
            f"training input {path} uses incompatible audit policy {policy!r} (expected {AUDIT_POLICY_VERSION!r}); "
            "regenerate the audited dataset"
        )

    schema_ver = raw_meta.get(META_SCHEMA_VERSION, b"").decode("utf-8")
    if schema_ver != str(DATASET_SCHEMA_VERSION):
        raise TrainingInputError(
            f"training input {path} has dataset schema version {schema_ver!r} "
            f"(expected {str(DATASET_SCHEMA_VERSION)!r}); regenerate the audited dataset"
        )

    if raw_meta.get(META_GMP_RETIRED, b"").decode("utf-8") != "true":
        raise TrainingInputError(f"training input {path} lacks GMP-retirement verification metadata")

    file_sha = sha256_file(path)
    quarantine_ids: set[str] = set()
    manifest_data: dict[str, Any] | None = None
    if check_manifest:
        manifest_path = path.parent / DATASET_MANIFEST_FILENAME
        if manifest_path.is_file():
            try:
                manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise TrainingInputError(f"dataset manifest {manifest_path} is unreadable: {exc}") from exc
            m_policy = manifest_data.get("audit_policy_version")
            if m_policy != AUDIT_POLICY_VERSION:
                raise TrainingInputError(
                    f"dataset manifest {manifest_path} has audit policy {m_policy!r} "
                    f"(expected {AUDIT_POLICY_VERSION!r}); regenerate the audited dataset"
                )
            m_sha = manifest_data.get("parquet_sha256")
            if m_sha and m_sha != file_sha:
                raise TrainingInputError(
                    f"training input {path} SHA-256 ({file_sha[:12]}) does not match {manifest_path} "
                    f"({str(m_sha)[:12]}); regenerate the audited dataset"
                )
        q_path = path.parent / "label_quarantine.parquet"
        if q_path.is_file():
            q_df = pd.read_parquet(q_path, columns=["ipo_id", "open_label_status"])
            mask = q_df["open_label_status"].astype("string").isin(list(_QUARANTINED_STATUSES))
            quarantine_ids.update(q_df.loc[mask, "ipo_id"].astype(str).tolist())

    df = pd.read_parquet(path)
    expected_dhash = raw_meta.get(META_DATA_HASH, b"").decode("utf-8")
    actual_dhash = compute_data_hash(df)
    if expected_dhash and expected_dhash != actual_dhash:
        raise TrainingInputError(
            f"training input {path} data hash ({actual_dhash}) does not match recorded hash ({expected_dhash}); "
            "regenerate the audited dataset"
        )
    if manifest_data and manifest_data.get("data_hash") and manifest_data["data_hash"] != actual_dhash:
        raise TrainingInputError(
            f"training input {path} data hash ({actual_dhash}) does not match manifest ({manifest_data['data_hash']})"
        )

    validate_training_frame(df, source_label=str(path), quarantine_ids=quarantine_ids)
    return {
        "path": str(path),
        "parquet_sha256": file_sha,
        "data_hash": actual_dhash,
        "audit_policy_version": policy,
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "dataset_version": raw_meta.get(META_DATASET_VERSION, b"").decode("utf-8"),
        "row_count": int(len(df)),
        "clean_open_count": int(pd.to_numeric(df["list_open_gain_pct"], errors="coerce").notna().sum()),
        "verified_flat_count": int((pd.to_numeric(df["list_open_gain_pct"], errors="coerce") == 0.0).sum()),
    }


def load_training_parquet(path: Path, *, check_manifest: bool = True) -> pd.DataFrame:
    """Validate and load an audited GMP-free Parquet training table."""
    meta = validate_training_parquet(path, check_manifest=check_manifest)
    df = pd.read_parquet(path)
    df.attrs["audit_policy_version"] = meta["audit_policy_version"]
    df.attrs["data_hash"] = meta["data_hash"]
    df.attrs["parquet_sha256"] = meta["parquet_sha256"]
    return df


def write_audited_training_parquet(
    df: pd.DataFrame,
    out_path: Path,
    *,
    audit_summary: dict[str, Any] | None = None,
    quarantine_df: pd.DataFrame | None = None,
    raw_inputs_available: bool = False,
    source_sha256: str | None = None,
    manifest_path: Path | None = None,
    also_write_paths: Sequence[Path] = (),
) -> dict[str, Any]:
    """Write an audited GMP-free training table with Arrow schema metadata and optional manifest."""
    q_ids: set[str] = set()
    if quarantine_df is not None and len(quarantine_df):
        mask = quarantine_df["open_label_status"].astype("string").isin(list(_QUARANTINED_STATUSES))
        q_ids.update(quarantine_df.loc[mask, "ipo_id"].astype(str).tolist())

    clean_df = df[list(ALL_COLS)].copy()
    validate_training_frame(clean_df, source_label="audited dataset output", quarantine_ids=q_ids)

    # Parquet promotes second-resolution timestamps to milliseconds on disk.
    for column in clean_df.select_dtypes(include=["datetime", "datetimetz"]):
        if clean_df[column].dt.unit == "s":
            clean_df[column] = clean_df[column].dt.as_unit("ms")
    table = pa.Table.from_pandas(clean_df, preserve_index=False)
    # Round-trip hash matches what pd.read_parquet returns so validate_training_parquet verifies identically.
    roundtrip_df = table.to_pandas()
    dhash = compute_data_hash(roundtrip_df)
    audited_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    dataset_version = f"v{DATASET_SCHEMA_VERSION}-{dhash}"

    meta = dict(table.schema.metadata or {})
    meta.update({
        META_POLICY_VERSION: AUDIT_POLICY_VERSION.encode("utf-8"),
        META_SCHEMA_VERSION: str(DATASET_SCHEMA_VERSION).encode("utf-8"),
        META_DATASET_VERSION: dataset_version.encode("utf-8"),
        META_DATA_HASH: dhash.encode("utf-8"),
        META_AUDITED_AT: audited_at.encode("utf-8"),
        META_RAW_AVAILABLE: (b"true" if raw_inputs_available else b"false"),
        META_GMP_RETIRED: b"true",
    })
    if source_sha256:
        meta[META_SOURCE_SHA256] = source_sha256.encode("utf-8")
    tagged_table = table.replace_schema_metadata(meta)

    targets = [Path(out_path), *[Path(p) for p in also_write_paths]]
    for tgt in targets:
        _atomic_write_bytes(tgt, lambda tmp: pq.write_table(tagged_table, tmp))

    primary_path = Path(out_path)
    parquet_sha = sha256_file(primary_path)
    open_s = pd.to_numeric(roundtrip_df["list_open_gain_pct"], errors="coerce")
    close_s = pd.to_numeric(roundtrip_df["list_close_gain_pct"], errors="coerce")

    manifest: dict[str, Any] = {
        "manifest_version": 1,
        "audit_policy_version": AUDIT_POLICY_VERSION,
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "dataset_version": dataset_version,
        "parquet_file": primary_path.name,
        "parquet_sha256": parquet_sha,
        "data_hash": dhash,
        "audited_at_utc": audited_at,
        "raw_inputs_available": bool(raw_inputs_available),
        "gmp_retired": True,
        "source_dataset_sha256": source_sha256,
        "row_count": int(len(roundtrip_df)),
        "clean_open_count": int(open_s.notna().sum()),
        "verified_flat_count": int((open_s == 0.0).sum()),
        "clean_close_count": int(close_s.notna().sum()),
        "quarantine_count": int(len(quarantine_df)) if quarantine_df is not None else 0,
    }
    if audit_summary is not None:
        manifest["summary_before_after"] = audit_summary.get("summary_before_after", {})

    if manifest_path is not None:
        m_path = Path(manifest_path)
        _atomic_write_bytes(
            m_path,
            lambda tmp: tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"),
        )
    return manifest


def materialize_audited_dataset(
    source_parquet: Path,
    out_dir: Path,
    *,
    raw_india_available: bool = False,
    indices_path: Path | None = None,
    audited_filename: str = AUDITED_IPOS_FILENAME,
) -> dict[str, Any]:
    """Audit an existing `ipos.parquet` and materialize versioned, GMP-free audited training artifacts."""
    from ipo_radar.data import build as B

    source_parquet = Path(source_parquet)
    out_dir = Path(out_dir)
    if not source_parquet.is_file():
        raise FileNotFoundError(f"{source_parquet} is missing")

    source_sha = sha256_file(source_parquet)
    raw_df = pd.read_parquet(source_parquet)
    _, audit_df, quarantine_df = audit_processed_ipos(source_parquet, raw_india_available=raw_india_available)

    idx_df = None
    eff_idx_path = indices_path if indices_path is not None else (source_parquet.parent / "indices.parquet")
    if eff_idx_path.is_file():
        idx_df = pd.read_parquet(eff_idx_path)

    india_mask = raw_df["market"].astype(str).isin(["IN_MAIN", "IN_SME"])
    frames = {
        "india": raw_df.loc[india_mask].reset_index(drop=True),
        "global": raw_df.loc[~india_mask].reset_index(drop=True),
    }
    built_df, report = B.build_frame(
        frames,
        idx_df,
        label_audit=audit_df,
        quarantine=quarantine_df,
        raw_inputs_available=raw_india_available,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    q_path = out_dir / "label_quarantine.parquet"
    _atomic_write_bytes(q_path, lambda tmp: report.quarantine.to_parquet(tmp, index=False))

    audited_path = out_dir / audited_filename
    legacy_path = out_dir / "ipos.parquet"
    also = (legacy_path,) if audited_path != legacy_path else ()
    manifest = write_audited_training_parquet(
        built_df,
        audited_path,
        audit_summary=report.label_audit,
        quarantine_df=report.quarantine,
        raw_inputs_available=raw_india_available,
        source_sha256=source_sha,
        manifest_path=out_dir / DATASET_MANIFEST_FILENAME,
        also_write_paths=also,
    )

    cov_text = B.coverage_markdown(built_df, report, datetime.now(timezone.utc))
    _atomic_write_bytes(out_dir / "COVERAGE.md", lambda tmp: tmp.write_text(cov_text, encoding="utf-8"))
    _atomic_write_bytes(
        out_dir / "label_audit.json",
        lambda tmp: tmp.write_text(json.dumps(report.label_audit, indent=2) + "\n", encoding="utf-8"),
    )
    _atomic_write_bytes(
        out_dir / "LABEL_AUDIT.md",
        lambda tmp: tmp.write_text(render_label_audit_markdown(report.label_audit), encoding="utf-8"),
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    from ipo_radar import config

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ipos", type=Path, default=None, help="Source ipos.parquet (default config.PROCESSED/ipos.parquet)")
    parser.add_argument("--out-md", type=Path, default=None, help="Optional Markdown report destination")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON aggregate audit destination")
    parser.add_argument("--out-quarantine", type=Path, default=None, help="Optional quarantined rows parquet destination")
    parser.add_argument("--materialize", action="store_true", help="Write versioned audited dataset + manifest into --out-dir")
    parser.add_argument("--out-dir", type=Path, default=None, help="Destination directory for --materialize (default config.PROCESSED)")
    args = parser.parse_args(argv)

    ipos_path = args.ipos or (config.PROCESSED / "ipos.parquet")
    if not ipos_path.exists():
        raise FileNotFoundError(f"{ipos_path} is missing")
    raw_india_ok = (config.RAW / "hf_indian_ipo").exists() and (config.RAW / "kaggle").exists()

    if args.materialize:
        dest_dir = args.out_dir or config.PROCESSED
        manifest = materialize_audited_dataset(ipos_path, dest_dir, raw_india_available=raw_india_ok)
        if args.out_md is not None:
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text((dest_dir / "LABEL_AUDIT.md").read_text(encoding="utf-8"), encoding="utf-8")
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text((dest_dir / "label_audit.json").read_text(encoding="utf-8"), encoding="utf-8")
        print(
            f"materialized {manifest['dataset_version']} ({manifest['parquet_file']}, "
            f"sha256={manifest['parquet_sha256'][:12]}, clean_open={manifest['clean_open_count']}, "
            f"verified_flat={manifest['verified_flat_count']})"
        )
        return

    audit, _, quarantine = audit_processed_ipos(ipos_path, raw_india_available=raw_india_ok)
    md = render_label_audit_markdown(audit)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if args.out_quarantine is not None:
        args.out_quarantine.parent.mkdir(parents=True, exist_ok=True)
        quarantine.to_parquet(args.out_quarantine, index=False)
    if args.out_md is None and args.out_json is None:
        print(md)
        print(f"quarantined_rows: {len(quarantine)}")


if __name__ == "__main__":
    main()
