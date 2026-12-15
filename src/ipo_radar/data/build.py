"""Merge the per-market tables into data/processed/ipos.parquet and write data/processed/COVERAGE.md.

Inputs are india.parquet and global.parquet, both required: a silently missing market would bias the model, so
a missing file raises FileNotFoundError. Context columns are recomputed from indices.parquet when it exists
(data.context.add_context); otherwise they stay NaN and COVERAGE.md says so. When two rows share an ipo_id the
row with more filled fields is kept. Impossible values (a non-positive price, a gain below -100%, a negative
subscription) are blanked, never clipped, and every blanking is counted in COVERAGE.md.
"""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ipo_radar import config
from ipo_radar.data import label_audit as LA
from ipo_radar.data.context import add_context
from ipo_radar.schema import (ALL_COLS, CONTEXT_COLS, DATE_COLS, ID_COLS, MARKETS, SUB_COLS, SUB_DAY_COLS)

INPUTS = ("india", "global")
STR_COLS = ID_COLS + ["currency", "source", "source_url"]
POSITIVE_COLS = ["issue_price", "price_low", "price_high", "lot_size", "issue_size_m", "issue_size_usd_m",
                 "mcap_issue_usd_m"]
PERCENT_COLS = ["fresh_issue_pct", "ofs_pct"]                       # 0 to 100 by definition
GAIN_COLS = ["list_open_gain_pct", "list_high_gain_pct", "list_low_gain_pct", "list_close_gain_pct"]
NON_NEGATIVE_COLS = SUB_COLS + SUB_DAY_COLS + ["n_underwriters"]
# One definition for every market (the per-market builders each counted different fields).
CORE_FOR_COUNT = ["issue_price", "issue_size_m", "listing_date", "list_open_gain_pct", "list_close_gain_pct"]
TRANSIENT_AUDIT_COLS = ("_open_label_status", "_open_label_reason")


@dataclass
class BuildReport:
    input_rows: dict[str, int] = field(default_factory=dict)
    coerce_failures: dict[str, int] = field(default_factory=dict)  # text that could not be read as number/date
    dropped: dict[str, int] = field(default_factory=dict)          # rows removed, with the reason
    blanked: dict[str, int] = field(default_factory=dict)          # cells set to missing, with the rule
    flagged: dict[str, int] = field(default_factory=dict)          # rows kept but suspicious or verified exceptions
    notes: list[str] = field(default_factory=list)
    context_filled: bool = False
    label_audit: dict[str, Any] = field(default_factory=dict)
    quarantine: pd.DataFrame = field(default_factory=LA.empty_quarantine_frame)


def _read_input(root: Path, name: str) -> pd.DataFrame:
    path = root / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: build the {name} table first")
    return pd.read_parquet(path)


def _conform(df: pd.DataFrame, label: str, report: BuildReport) -> pd.DataFrame:
    """Exactly schema.ALL_COLS in order, with the dtype each column type needs. Missing columns become NaN."""
    extra = [c for c in df.columns if c not in ALL_COLS and c not in TRANSIENT_AUDIT_COLS]
    if extra:
        report.notes.append(f"{label}: columns not in the schema dropped: {', '.join(map(str, extra))}")
    absent = [c for c in ALL_COLS if c not in df.columns]
    if absent:
        report.notes.append(f"{label}: columns absent, written as missing: {', '.join(absent)}")
    out = pd.DataFrame(index=df.index)
    for col in ALL_COLS:
        src = df[col] if col in df.columns else pd.Series(np.nan, index=df.index, dtype="object")
        if col in STR_COLS:
            out[col] = src.astype("string")
        elif col in DATE_COLS:
            parsed = pd.to_datetime(src, errors="coerce")
            _count_failures(report, f"{label}.{col}", src, parsed)
            out[col] = parsed.astype("datetime64[ns]")
        elif col == "n_missing_core":
            out[col] = 0.0                                      # recomputed in _finish
        else:
            num = pd.to_numeric(src, errors="coerce")
            _count_failures(report, f"{label}.{col}", src, num)
            out[col] = num.astype("float64")
    return out


def _count_failures(report: BuildReport, key: str, src: pd.Series, out: pd.Series) -> None:
    failed = int((src.notna() & out.isna()).sum())
    if failed:
        report.coerce_failures[key] = failed


def _blank(df: pd.DataFrame, mask: pd.Series, cols: list[str], rule: str, report: BuildReport) -> None:
    hits = 0
    for col in cols:
        hit = mask & df[col].notna()
        hits += int(hit.sum())
        df.loc[hit, col] = np.nan
    if hits:
        report.blanked[rule] = report.blanked.get(rule, 0) + hits


def _sanity(
    df: pd.DataFrame,
    report: BuildReport,
    *,
    verified_flat_mask: pd.Series | None = None,
    disputed_mask: pd.Series | None = None,
) -> None:
    vflat = verified_flat_mask.fillna(False) if verified_flat_mask is not None else pd.Series(False, index=df.index)
    disp = disputed_mask.fillna(False) if disputed_mask is not None else pd.Series(False, index=df.index)

    for col in POSITIVE_COLS:
        _blank(df, df[col] <= 0, [col], f"{col} not positive", report)
    _blank(df, df["issue_price"].isna(), ["list_open_gain_pct"], "list_open_gain_pct invalid denominator", report)
    _blank(df, df["price_low"] > df["price_high"], ["price_low", "price_high"], "price band inverted", report)
    for col in PERCENT_COLS:
        _blank(df, (df[col] < 0) | (df[col] > 100), [col], f"{col} outside 0-100", report)
    for col in GAIN_COLS:
        _blank(df, df[col] < -100, [col], f"{col} below -100%", report)

    _blank(df, disp, ["list_open_gain_pct"], "list_open_gain_pct disputed (quarantined)", report)

    # Verified flat listings (exact 0.0 corroborated by primary exchange / multiple sources) survive;
    # unverified exact-zero opening returns and non-open exact zeros remain treated as placeholders.
    kept_flat = int(((df["list_open_gain_pct"] == 0) & vflat & df["issue_price"].notna()).sum())
    if kept_flat:
        report.flagged["list_open_gain_pct verified flat (kept)"] = kept_flat

    for col in GAIN_COLS + SUB_COLS + SUB_DAY_COLS:
        mask = (df[col] == 0) & ~vflat if col == "list_open_gain_pct" else (df[col] == 0)
        _blank(df, mask, [col], f"{col} exactly 0 (placeholder)", report)

    for col in NON_NEGATIVE_COLS:
        _blank(df, df[col] < 0, [col], f"{col} negative", report)
    _blank(df, df["is_loss_making"].notna() & ~df["is_loss_making"].isin([0, 1]), ["is_loss_making"],
           "is_loss_making not 0/1", report)
    _blank(df, df["n_underwriters"].notna() & (df["n_underwriters"] != df["n_underwriters"].round()),
           ["n_underwriters"], "n_underwriters not whole", report)
    # Dates out of order are kept and flagged: which date is wrong cannot be known from the row.
    for name, late, early in (("close before open", "open_date", "close_date"),
                              ("listing before close", "close_date", "listing_date")):
        bad = int((df[early] < df[late]).sum())
        if bad:
            report.flagged[name] = bad


def _collect_upstream_audit(
    frames: Mapping[str, pd.DataFrame],
    label_audit: pd.DataFrame | None,
    quarantine: pd.DataFrame | None,
) -> tuple[dict[str, tuple[str, str]], dict[str, dict[str, object]], pd.DataFrame, int]:
    status_map: dict[str, tuple[str, str]] = {}
    extra_meta: dict[str, dict[str, object]] = {}
    q_parts: list[pd.DataFrame] = []
    sec_excluded = 0

    audit_dfs: list[pd.DataFrame] = []
    if label_audit is not None and len(label_audit):
        audit_dfs.append(label_audit)
    for raw in frames.values():
        sec_excluded += int(raw.attrs.get("secondary_exchange_excluded", 0) or 0)
        att_status = raw.attrs.get("label_status")
        if isinstance(att_status, Mapping):
            for iid, pair in att_status.items():
                if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                    status_map[str(iid)] = (str(pair[0]), str(pair[1]))
        att_audit = raw.attrs.get("label_audit")
        if isinstance(att_audit, pd.DataFrame) and len(att_audit):
            audit_dfs.append(att_audit)
        att_q = raw.attrs.get("label_quarantine")
        if isinstance(att_q, pd.DataFrame) and len(att_q):
            q_parts.append(att_q)
        if "_open_label_status" in raw.columns and "ipo_id" in raw.columns:
            reasons = (
                raw["_open_label_reason"]
                if "_open_label_reason" in raw.columns
                else pd.Series("inline", index=raw.index)
            )
            for iid, st, rsn in zip(raw["ipo_id"], raw["_open_label_status"], reasons):
                if pd.notna(iid) and pd.notna(st):
                    status_map[str(iid)] = (str(st), str(rsn) if pd.notna(rsn) else "")

    for adf in audit_dfs:
        for row in adf.itertuples(index=False):
            iid = str(row.ipo_id)
            status_map[iid] = (str(row.open_label_status), str(row.open_label_reason))
            extra_meta[iid] = {
                "selected_exchange": getattr(row, "selected_exchange", ""),
                "px_open": getattr(row, "px_open", np.nan),
                "n_open_sources": int(getattr(row, "n_open_sources", 0) or 0),
                "is_disputed": bool(getattr(row, "is_disputed", False)),
            }

    if quarantine is not None and len(quarantine):
        q_parts.append(quarantine)
    q_all = pd.concat(q_parts, ignore_index=True) if q_parts else LA.empty_quarantine_frame()
    if len(q_all):
        q_all = q_all.drop_duplicates("ipo_id", keep="first").reset_index(drop=True)
    return status_map, extra_meta, q_all, sec_excluded


def _finalize_audit_outputs(
    df: pd.DataFrame,
    before_open: pd.Series,
    before_issue: pd.Series,
    report: BuildReport,
    status_map: dict[str, tuple[str, str]],
    extra_meta: dict[str, dict[str, object]],
    upstream_quarantine: pd.DataFrame,
    sec_excluded: int,
    *,
    raw_inputs_available: bool | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    statuses: list[str] = []
    reasons: list[str] = []
    selected_exch: list[str] = []
    px_opens: list[float] = []
    n_srcs: list[int] = []
    disp_flags: list[bool] = []
    cand_gains: list[float] = []
    extra_q: list[dict[str, object]] = []

    q_by_id = (
        upstream_quarantine.set_index("ipo_id").to_dict("index")
        if len(upstream_quarantine)
        else {}
    )

    for idx, row in df.iterrows():
        iid = str(row["ipo_id"])
        b_open = LA._finite_float(before_open.loc[idx])
        b_iss = LA._finite_float(before_issue.loc[idx])
        a_iss = LA._finite_float(row["issue_price"])
        a_open = LA._finite_float(row["list_open_gain_pct"])
        up_st, up_rsn = status_map.get(iid, ("", ""))
        meta = extra_meta.get(iid, {})
        sel_ex = str(meta.get("selected_exchange") or LA.select_primary_exchange(row["exchange"])[0])
        selected_exch.append(sel_ex)
        px_opens.append(float(meta["px_open"]) if meta.get("px_open") is not None and pd.notna(meta.get("px_open")) else np.nan)
        n_srcs.append(int(meta.get("n_open_sources") or (1 if pd.notna(a_open) else 0)))

        if up_st in (LA.STATUS_DISPUTED, LA.STATUS_UNRESOLVED, LA.STATUS_PLACEHOLDER_ZERO) and a_open is None:
            st, rsn = up_st, (up_rsn or up_st)
        elif a_iss is None or a_iss <= 0.0:
            st, rsn = LA.STATUS_INVALID_DENOMINATOR, "issue_price_missing_or_not_positive"
        elif b_open is None:
            st, rsn = LA.STATUS_MISSING_PRICE, (up_rsn or "missing_listing_open")
        elif b_open < -100.0:
            st, rsn = LA.STATUS_DISPUTED, "gain_below_minus_100"
        elif a_open is None and b_open == 0.0:
            st, rsn = LA.STATUS_PLACEHOLDER_ZERO, (up_rsn or "unverified_exact_zero_open")
        elif a_open == 0.0 and up_st == LA.STATUS_VERIFIED_FLAT:
            st, rsn = LA.STATUS_VERIFIED_FLAT, (up_rsn or "verified_flat")
        elif a_open is None:
            st, rsn = LA.STATUS_DISPUTED, (up_rsn or "blanked_during_sanity")
        else:
            st, rsn = LA.STATUS_VALID_NONZERO, (up_rsn or "valid_nonzero")

        is_disp = st in (LA.STATUS_DISPUTED, LA.STATUS_UNRESOLVED)
        statuses.append(st)
        reasons.append(rsn)
        disp_flags.append(is_disp)

        cand = np.nan
        if iid in q_by_id and pd.notna(q_by_id[iid].get("candidate_open_gain_pct")):
            cand = float(q_by_id[iid]["candidate_open_gain_pct"])
        elif b_open is not None and st in (LA.STATUS_PLACEHOLDER_ZERO, LA.STATUS_DISPUTED, LA.STATUS_UNRESOLVED):
            cand = b_open
        cand_gains.append(cand)

        if st in (LA.STATUS_DISPUTED, LA.STATUS_PLACEHOLDER_ZERO, LA.STATUS_UNRESOLVED) and iid not in q_by_id:
            extra_q.append({
                "ipo_id": iid,
                "market": row["market"],
                "listing_date": row["listing_date"],
                "exchange": row["exchange"],
                "selected_exchange": sel_ex,
                "open_label_status": st,
                "open_label_reason": rsn,
                "issue_price": b_iss,
                "px_open": px_opens[-1],
                "reconstructed_open_gain_pct": a_open if a_open is not None else np.nan,
                "candidate_open_gain_pct": cand,
                "candidate_values": json.dumps({"input_open_gain_pct": b_open, "input_issue_price": b_iss}),
                "source": row["source"],
            })

    ld = pd.to_datetime(df["listing_date"], errors="coerce")
    audit_df = pd.DataFrame({
        "ipo_id": df["ipo_id"].astype("string"),
        "market": df["market"].astype("string"),
        "listing_date": ld,
        "listing_year": ld.dt.year.astype("Int64"),
        "exchange": df["exchange"].astype("string"),
        "selected_exchange": pd.Series(selected_exch, index=df.index, dtype="string"),
        "source": df["source"].astype("string"),
        "issue_price": pd.to_numeric(df["issue_price"], errors="coerce"),
        "px_open": pd.Series(px_opens, index=df.index, dtype="float64"),
        "reconstructed_open_gain_pct": pd.to_numeric(df["list_open_gain_pct"], errors="coerce"),
        "open_label_status": pd.Series(statuses, index=df.index, dtype="string"),
        "open_label_reason": pd.Series(reasons, index=df.index, dtype="string"),
        "is_disputed": pd.Series(disp_flags, index=df.index, dtype="bool"),
        "n_open_sources": pd.Series(n_srcs, index=df.index, dtype="int64"),
    }, columns=LA.OPEN_AUDIT_COLS)

    q_frames = [upstream_quarantine] if len(upstream_quarantine) else []
    if extra_q:
        q_frames.append(pd.DataFrame(extra_q, columns=LA.QUARANTINE_COLS))
    quarantine_df = (
        pd.concat(q_frames, ignore_index=True).drop_duplicates("ipo_id", keep="first").reset_index(drop=True)
        if q_frames
        else LA.empty_quarantine_frame()
    )

    dups = int(report.dropped.get("duplicate ipo_id (less filled row)", 0))
    eff_raw = bool(extra_meta or status_map) if raw_inputs_available is None else bool(raw_inputs_available)
    audit_summary = LA.aggregate_label_audit(
        audit_df,
        before_open=before_open,
        after_open=df["list_open_gain_pct"],
        duplicates_dropped=dups,
        secondary_exchange_excluded=sec_excluded,
        raw_inputs_available=eff_raw,
        candidate_open=pd.Series(cand_gains, index=df.index, dtype="float64"),
        sensitivity_df=df[["market", "list_open_gain_pct"]],
        notes=report.notes,
    )
    return audit_summary, quarantine_df


def build_frame(
    frames: Mapping[str, pd.DataFrame],
    indices: pd.DataFrame | None = None,
    *,
    label_audit: pd.DataFrame | None = None,
    quarantine: pd.DataFrame | None = None,
    raw_inputs_available: bool | None = None,
) -> tuple[pd.DataFrame, BuildReport]:
    """Pure merge: conform, drop, sanity-check, audit labels, add context."""
    report = BuildReport()
    status_map, extra_meta, upstream_q, sec_excluded = _collect_upstream_audit(frames, label_audit, quarantine)
    parts = []
    for label, raw in frames.items():
        report.input_rows[label] = len(raw)
        part = _conform(raw, label, report)
        unknown = sorted(set(part["market"].dropna()) - set(MARKETS))
        if unknown:
            raise ValueError(f"{label}: unknown market values {unknown}; expected one of {MARKETS}")
        no_market = part["market"].isna()
        if no_market.any():
            report.dropped[f"{label}: no market"] = int(no_market.sum())
            part = part[~no_market]
        no_id = part["ipo_id"].isna()
        if no_id.any():
            report.dropped[f"{label}: no ipo_id"] = int(no_id.sum())
            part = part[~no_id]
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)

    filled = df[ALL_COLS].notna().sum(axis=1)
    keep = df.assign(_filled=filled).sort_values("_filled", ascending=False, kind="stable")
    before = len(keep)
    keep = keep.drop_duplicates("ipo_id", keep="first").drop(columns="_filled")
    if before > len(keep):
        report.dropped["duplicate ipo_id (less filled row)"] = before - len(keep)
    df = keep.sort_values(["listing_date", "ipo_id"], na_position="last").reset_index(drop=True)

    before_open = df["list_open_gain_pct"].copy()
    before_issue = df["issue_price"].copy()
    vflat_mask = pd.Series(
        [status_map.get(str(iid), ("", ""))[0] == LA.STATUS_VERIFIED_FLAT for iid in df["ipo_id"]],
        index=df.index,
        dtype="bool",
    )
    disp_mask = pd.Series(
        [status_map.get(str(iid), ("", ""))[0] in (LA.STATUS_DISPUTED, LA.STATUS_UNRESOLVED) for iid in df["ipo_id"]],
        index=df.index,
        dtype="bool",
    )

    _sanity(df, report, verified_flat_mask=vflat_mask, disputed_mask=disp_mask)
    if indices is not None:
        df = add_context(df, indices)
        report.context_filled = True
    else:
        for col in CONTEXT_COLS:
            df[col] = np.nan
        report.notes.append("indices.parquet not found: context columns are NaN")
    df["n_missing_core"] = df[CORE_FOR_COUNT].isna().sum(axis=1).astype("int64")
    out = df[ALL_COLS].reset_index(drop=True)
    report.label_audit, report.quarantine = _finalize_audit_outputs(
        out, before_open, before_issue, report, status_map, extra_meta, upstream_q, sec_excluded,
        raw_inputs_available=raw_inputs_available,
    )
    return out, report


def _md_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def coverage_markdown(df: pd.DataFrame, report: BuildReport, built_at: datetime) -> str:
    """Per market: row count, listing-year histogram and non-null share of every column."""
    markets = [m for m in MARKETS if m in set(df["market"].dropna())]
    lines = [
        "# Coverage of data/processed/ipos.parquet", "",
        f"Built {built_at.strftime('%Y-%m-%d %H:%M UTC')}. Rows: {len(df)}. Each market is listed separately; "
        "non-null shares are over the rows of that market. Missing values are NaN, never 0.", "",
        "## Rows per market", "",
    ]
    rows = []
    for m in markets:
        sub = df[df["market"] == m]
        years = sub["listing_date"].dt.year.dropna()
        span = f"{int(years.min())}-{int(years.max())}" if len(years) else "no listing dates"
        rows.append([m, len(sub), int(sub["list_open_gain_pct"].notna().sum()),
                     int(sub["list_close_gain_pct"].notna().sum()), span])
    lines += [_md_table(["market", "rows", "open-gain target", "close-gain target", "listing years"], rows), ""]

    lines += ["## Listing-year histogram", ""]
    years = sorted(df["listing_date"].dt.year.dropna().astype(int).unique())
    hist = []
    for y in years:
        cells = [int(((df["market"] == m) & (df["listing_date"].dt.year == y)).sum()) for m in markets]
        hist.append([y, *cells])
    lines += [_md_table(["listing year", *markets], hist) if hist else "No listing dates.", ""]

    lines += ["## Non-null share by column (%)", ""]
    cols = ["all", *markets]
    table = []
    for col in ALL_COLS:
        row = [col, f"{df[col].notna().mean() * 100:.1f}" if len(df) else "-"]
        for m in markets:
            sub = df.loc[df["market"] == m, col]
            row.append(f"{sub.notna().mean() * 100:.1f}" if len(sub) else "-")
        table.append(row)
    lines += [_md_table(["column", *cols], table), ""]

    lines += ["## Build notes", ""]
    lines.append("- Input rows: " + (", ".join(f"{k} {v}" for k, v in report.input_rows.items()) or "none"))
    lines.append("- Context columns: " + ("filled from indices.parquet (data.context.add_context)"
                                          if report.context_filled else "NOT filled (NaN)"))
    if report.label_audit:
        sm = report.label_audit["summary_before_after"]
        st = sm["status_counts"]
        lines.append(
            f"- Label audit: clean_open={sm['after_open_non_null']}, "
            f"verified_flat={sm['after_open_verified_flat']}, "
            f"placeholder_zero={st.get(LA.STATUS_PLACEHOLDER_ZERO, 0)}, "
            f"disputed={st.get(LA.STATUS_DISPUTED, 0)}, "
            f"unresolved={st.get(LA.STATUS_UNRESOLVED, 0)} (see LABEL_AUDIT.md)."
        )
    for title, data in (("Dropped", report.dropped), ("Blanked cells (kept row, value set to missing)", report.blanked),
                        ("Flagged, kept as they are", report.flagged),
                        ("Text that could not be read (set to missing)", report.coerce_failures)):
        if data:
            lines.append(f"- {title}: " + "; ".join(f"{k}: {v}" for k, v in data.items()))
        else:
            lines.append(f"- {title}: none")
    lines += [f"- {n}" for n in report.notes]
    return "\n".join(lines) + "\n"


def _atomic_write(path: Path, write) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def build_all(processed: Path | None = None) -> Path:
    """Read india/global (and indices/label audit sidecars when present); write ipos.parquet, COVERAGE.md, and label audit outputs."""
    root = processed or config.PROCESSED
    frames = {name: _read_input(root, name) for name in INPUTS}
    idx_path = root / "indices.parquet"
    indices = pd.read_parquet(idx_path) if idx_path.exists() else None
    audit_path = root / "india_label_audit.parquet"
    label_audit_df = pd.read_parquet(audit_path) if audit_path.exists() else None
    q_path = root / "india_label_quarantine.parquet"
    quarantine_df = pd.read_parquet(q_path) if q_path.exists() else None

    df, report = build_frame(frames, indices, label_audit=label_audit_df, quarantine=quarantine_df)
    out = root / "ipos.parquet"
    audited_out = root / LA.AUDITED_IPOS_FILENAME
    _atomic_write(root / "label_quarantine.parquet", lambda p: report.quarantine.to_parquet(p, index=False))
    LA.write_audited_training_parquet(
        df,
        audited_out,
        audit_summary=report.label_audit,
        quarantine_df=report.quarantine,
        raw_inputs_available=bool(report.label_audit.get("policy", {}).get("raw_inputs_available")),
        manifest_path=root / LA.DATASET_MANIFEST_FILENAME,
        also_write_paths=(out,),
    )
    text = coverage_markdown(df, report, datetime.now(timezone.utc))
    _atomic_write(root / "COVERAGE.md", lambda p: p.write_text(text, encoding="utf-8"))
    _atomic_write(root / "label_audit.json", lambda p: p.write_text(json.dumps(report.label_audit, indent=2), encoding="utf-8"))
    _atomic_write(root / "LABEL_AUDIT.md", lambda p: p.write_text(LA.render_label_audit_markdown(report.label_audit), encoding="utf-8"))
    return out


def main() -> None:
    path = build_all()
    df = pd.read_parquet(path)
    counts = df["market"].value_counts().to_dict()
    print(f"wrote {path} ({len(df)} rows: {counts})")
    print(f"wrote {path.with_name('COVERAGE.md')}")


if __name__ == "__main__":
    main()
