"""Strictly read-only offline inventory of all historical and local IPO Radar data sources.

Measures formats, schema versions, date bounds, row/IPO counts, Mainboard/SME splits,
clean open/close label counts, field availability, genuine timestamped pre-cutoff
observation counts, SHA-256 digests, provenance, limitations, and licensing notes
without modifying any files, creating SQLite WAL/SHM sidecars, or making network calls.
"""
from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ipo_radar import config
from ipo_radar.data.exchange_native.contracts import SCHEMA_VERSION, ensure_aware_utc
from ipo_radar.data.exchange_native.subscriptions import coerce_observation_record
from ipo_radar.data.label_audit import (
    AUDIT_POLICY_VERSION,
    TrainingInputError,
    read_parquet_audit_metadata,
    select_primary_exchange,
    sha256_file,
    valid_open_label_mask,
    validate_training_parquet,
)
from ipo_radar.live import filing_import, observation_store, snapshots
from ipo_radar.schema import CONTEXT_COLS, SUB_COLS, SUB_DAY_COLS

INDIA_MARKETS: tuple[str, ...] = ("IN_MAIN", "IN_SME")
FUNDAMENTAL_COLS: tuple[str, ...] = (
    "pe_issue",
    "roe",
    "roce",
    "debt_equity",
    "revenue_growth_pct",
    "pat_margin_pct",
    "is_loss_making",
    "anchor_pct",
    "n_underwriters",
    "mcap_issue_usd_m",
)

_GMP_TS_RE = re.compile(r"(\d{8}T\d{6}Z)")

PROVENANCE_AND_LICENSING: dict[str, dict[str, Any]] = {
    "hf_indian_ipo_datasets": {
        "source_name": "HuggingFace sohomghosh/Indian_IPO_datasets",
        "license": "CC BY-NC-SA 4.0 (personal, non-commercial use only)",
        "upstream_origin": "chittorgarh.com IPO sheets (legacy investorgain.com GMP sheets retired in Task 03)",
        "limitations": [
            "Derived outputs inherit CC BY-NC-SA 4.0 non-commercial share-alike restrictions.",
            "Static spreadsheet snapshot without per-observation capture timestamps.",
            "Raw Excel workbooks are absent in the current workspace checkout; per-source raw px_open prices cannot be re-verified locally.",
        ],
    },
    "kaggle_static_snapshots": {
        "source_name": "Kaggle static IPO & index datasets (8 India + 6 global IPO + index snapshots)",
        "license": "Mixed: CC0-1.0 (karanammithul, balabaskar, thedevastator, proselotis, shivamb), CC-BY-SA-4.0 (amansingh2116), DbCL-1.0 (thabresh), MIT (nikhilraj7700, rimarusama, ng3412), Apache-2.0 (eren2222), CC-BY-NC-SA-4.0 (leanderangelo), other/research-only (rohandeogaonkar, warcoder)",
        "upstream_origin": "MoneyControl, Chittorgarh, NSE/BSE historical tables, IPO Scoop, HKEX, IDX",
        "limitations": [
            "Static non-timestamped historical snapshots; lacks intraday or pre-cutoff capture clocks.",
            "Raw Kaggle archives are absent in the current workspace checkout.",
            "Non-India datasets (US, HK, Indonesia) differ in market microstructure and cannot serve as India exchange-native examples.",
        ],
    },
    "nse_chittorgarh_local": {
        "source_name": "Local NSE & Chittorgarh raw snapshots (data/raw/nse, data/raw/chittorgarh)",
        "license": "Local-only personal research artifacts (subject to NSE / Chittorgarh terms; non-redistributable)",
        "upstream_origin": "Direct local HTML/JSON captures from NSE India and Chittorgarh",
        "limitations": [
            "Covers only a small recent subset of IPOs rather than multi-year historical depth.",
            "Not independently audited as full multi-year exchange tick/OHLC history.",
        ],
    },
    "gmp_retired_artifacts": {
        "source_name": "Historical GMP artifacts (data/raw/gmp/{investorgain,ipocentral,ipopremium,ipowatch})",
        "license": "Local-only excluded historical artifacts",
        "upstream_origin": "Unofficial grey-market premium pages/APIs",
        "limitations": [
            "Retired end-to-end in Task 03; strictly excluded from features, training tables, and modeling.",
        ],
    },
}


def open_sqlite_readonly(db_path: Path) -> sqlite3.Connection | None:
    """Open an existing SQLite database strictly read-only without creating WAL/SHM sidecars.

    Returns ``None`` if ``db_path`` does not exist or has an uncheckpointed WAL lacking ``-shm``.
    """
    path = Path(db_path)
    if not path.exists() or not path.is_file():
        return None
    wal = Path(f"{path}-wal")
    shm = Path(f"{path}-shm")
    active_wal = wal.exists() and wal.stat().st_size > 0
    if active_wal and not shm.exists():
        return None
    suffix = "?mode=ro" if active_wal else "?mode=ro&immutable=1"
    conn = sqlite3.connect(path.resolve().as_uri() + suffix, uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    return conn


def _iso_date_str(val: object) -> str | None:
    if val is None or pd.isna(val):
        return None
    ts = pd.to_datetime(val, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.strftime("%Y-%m-%d")


def _finite_mask(series: pd.Series) -> pd.Series:
    num = pd.to_numeric(series, errors="coerce")
    return num.notna() & np.isfinite(num)


def _positive_mask(series: pd.Series) -> pd.Series:
    num = pd.to_numeric(series, errors="coerce")
    return num.notna() & np.isfinite(num) & (num > 0.0)


def measure_india_field_usability(
    df: pd.DataFrame,
    *,
    quarantine_ids: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Measure usable field counts dynamically across India (`IN_MAIN`, `IN_SME`) rows."""
    if "market" not in df.columns:
        return {"india_rows": 0, "mainboard_rows": 0, "sme_rows": 0, "fields": {}}

    india_mask = df["market"].astype(str).isin(INDIA_MARKETS)
    ind = df.loc[india_mask].copy()
    n_ind = int(len(ind))
    n_main = int((ind["market"].astype(str) == "IN_MAIN").sum())
    n_sme = int((ind["market"].astype(str) == "IN_SME").sum())

    if n_ind == 0:
        return {"india_rows": 0, "mainboard_rows": 0, "sme_rows": 0, "fields": {}}

    valid_open_arr, _ = valid_open_label_mask(ind)
    not_quarantined = (
        ~ind["ipo_id"].astype(str).isin(quarantine_ids)
        if quarantine_ids and "ipo_id" in ind.columns
        else pd.Series(True, index=ind.index)
    )
    clean_open_mask = (
        _finite_mask(ind["list_open_gain_pct"])
        & pd.Series(valid_open_arr, index=ind.index)
        & not_quarantined
        if "list_open_gain_pct" in ind.columns
        else pd.Series(False, index=ind.index)
    )

    def _counts(mask: pd.Series) -> dict[str, int]:
        m_main = ind["market"].astype(str) == "IN_MAIN"
        m_sme = ind["market"].astype(str) == "IN_SME"
        return {
            "total": int(mask.sum()),
            "IN_MAIN": int((mask & m_main).sum()),
            "IN_SME": int((mask & m_sme).sum()),
        }

    fields: dict[str, dict[str, int]] = {}
    for col in ("open_date", "close_date", "listing_date"):
        if col in ind.columns:
            fields[col] = _counts(pd.to_datetime(ind[col], errors="coerce").notna())
        else:
            fields[col] = _counts(pd.Series(False, index=ind.index))

    for col in ("issue_price", "issue_size_m", "lot_size", "price_low", "price_high"):
        if col in ind.columns:
            fields[col] = _counts(_positive_mask(ind[col]))
        else:
            fields[col] = _counts(pd.Series(False, index=ind.index))

    if {"price_low", "price_high"} <= set(ind.columns):
        fields["price_band_both"] = _counts(_positive_mask(ind["price_low"]) & _positive_mask(ind["price_high"]))

    fields["list_open_gain_pct_clean"] = _counts(clean_open_mask)
    if "list_close_gain_pct" in ind.columns:
        fields["list_close_gain_pct_finite"] = _counts(_finite_mask(ind["list_close_gain_pct"]))
    else:
        fields["list_close_gain_pct_finite"] = _counts(pd.Series(False, index=ind.index))

    for col in ("fresh_issue_pct", "ofs_pct"):
        if col in ind.columns:
            num = pd.to_numeric(ind[col], errors="coerce")
            fields[col] = _counts(num.notna() & np.isfinite(num) & (num >= 0.0) & (num <= 100.0))
        else:
            fields[col] = _counts(pd.Series(False, index=ind.index))

    if "exchange" in ind.columns:
        exch_str = ind["exchange"].fillna("").astype(str).str.strip()
        exch_present = exch_str != ""
        fields["exchange_tokens_present"] = _counts(exch_present)
        selected = exch_str.map(lambda v: select_primary_exchange(v)[0] or "unknown")
        exchange_breakdown = {str(k): int(v) for k, v in selected.value_counts().items()}
    else:
        fields["exchange_tokens_present"] = _counts(pd.Series(False, index=ind.index))
        exchange_breakdown = {"unknown": n_ind}

    if "symbol" in ind.columns:
        fields["symbol_present"] = _counts(ind["symbol"].fillna("").astype(str).str.strip() != "")

    sub_present_cols = [c for c in SUB_COLS if c in ind.columns]
    any_cat_sub = pd.Series(False, index=ind.index)
    for c in sub_present_cols:
        mask = _finite_mask(ind[c])
        fields[c] = _counts(mask)
        any_cat_sub |= mask
    fields["any_category_subscription"] = _counts(any_cat_sub)

    day_present_cols = [c for c in SUB_DAY_COLS if c in ind.columns]
    any_day_sub = pd.Series(False, index=ind.index)
    for c in day_present_cols:
        mask = _finite_mask(ind[c])
        any_day_sub |= mask
    fields["any_daywise_subscription"] = _counts(any_day_sub)
    for d in (1, 2, 3):
        col = f"sub_total_d{d}"
        if col in ind.columns:
            fields[col] = _counts(_finite_mask(ind[col]))

    any_fundamental = pd.Series(False, index=ind.index)
    for c in FUNDAMENTAL_COLS:
        if c in ind.columns:
            mask = _finite_mask(ind[c])
            fields[c] = _counts(mask)
            any_fundamental |= mask
        else:
            fields[c] = _counts(pd.Series(False, index=ind.index))
    fields["any_fundamental"] = _counts(any_fundamental)

    for c in CONTEXT_COLS:
        if c in ind.columns:
            fields[c] = _counts(_finite_mask(ind[c]))

    return {
        "india_rows": n_ind,
        "mainboard_rows": n_main,
        "sme_rows": n_sme,
        "selected_exchange_breakdown": exchange_breakdown,
        "fields": fields,
    }


def _inspect_parquet(path: Path) -> dict[str, Any]:
    schema = pq.read_schema(path)
    meta = read_parquet_audit_metadata(path)
    df = pd.read_parquet(path)
    col_names = [str(c) for c in df.columns]
    gmp_cols = [c for c in col_names if "gmp" in c.lower()]

    info: dict[str, Any] = {
        "filename": path.name,
        "format": "parquet",
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
        "row_count": int(len(df)),
        "column_count": int(len(col_names)),
        "columns": col_names,
        "gmp_columns": gmp_cols,
        "audit_metadata": meta,
        "schema_version": meta.get("ipo_radar_dataset_schema_version")
        or meta.get("ipo_radar_audit_policy_version")
        or "unversioned",
    }

    if "ipo_id" in df.columns and "market" in df.columns and "list_open_gain_pct" in df.columns:
        valid_mask, disputed_mask = valid_open_label_mask(df)
        open_finite = _finite_mask(df["list_open_gain_pct"])
        close_finite = _finite_mask(df["list_close_gain_pct"]) if "list_close_gain_pct" in df.columns else pd.Series(False, index=df.index)
        clean_open = open_finite & pd.Series(valid_mask, index=df.index)
        verified_flat = clean_open & (pd.to_numeric(df["list_open_gain_pct"], errors="coerce") == 0.0)
        india_mask = df["market"].astype(str).isin(INDIA_MARKETS)

        q_ids: set[str] = set()
        q_sibling = path.parent / "label_quarantine.parquet"
        if q_sibling.is_file():
            q_df = pd.read_parquet(q_sibling, columns=["ipo_id"])
            q_ids.update(q_df["ipo_id"].astype(str).tolist())

        # Check validation status cleanly for training parquets
        validation_ok = False
        validation_error: str | None = None
        if path.name in ("ipos.audited-v2.parquet", "ipos.parquet"):
            try:
                validate_training_parquet(path, check_manifest=(path.name == "ipos.audited-v2.parquet"))
                validation_ok = True
            except TrainingInputError as exc:
                validation_error = str(exc)

        ld = pd.to_datetime(df["listing_date"], errors="coerce") if "listing_date" in df.columns else pd.Series(pd.NaT, index=df.index)
        od = pd.to_datetime(df["open_date"], errors="coerce") if "open_date" in df.columns else pd.Series(pd.NaT, index=df.index)

        market_counts = {str(k): int(v) for k, v in df["market"].astype(str).value_counts().items()}
        info.update({
            "kind": "ipo_dataset",
            "unique_ipos": int(df["ipo_id"].nunique()),
            "market_counts": market_counts,
            "india_rows": int(india_mask.sum()),
            "mainboard_rows": int((df["market"].astype(str) == "IN_MAIN").sum()),
            "sme_rows": int((df["market"].astype(str) == "IN_SME").sum()),
            "non_india_rows": int((~india_mask).sum()),
            "clean_open_labels": int(clean_open.sum()),
            "verified_flat_open_labels": int(verified_flat.sum()),
            "disputed_or_unverified_open_rows": int(disputed_mask.sum()),
            "clean_close_labels": int(close_finite.sum()),
            "india_clean_open_labels": int((clean_open & india_mask).sum()),
            "india_verified_flat_open_labels": int((verified_flat & india_mask).sum()),
            "india_clean_close_labels": int((close_finite & india_mask).sum()),
            "date_range": {
                "listing_date_min": _iso_date_str(ld.min()),
                "listing_date_max": _iso_date_str(ld.max()),
                "open_date_min": _iso_date_str(od.min()),
                "open_date_max": _iso_date_str(od.max()),
            },
            "top_sources": (
                {str(k): int(v) for k, v in df["source"].astype(str).value_counts().head(15).items()}
                if "source" in df.columns
                else {}
            ),
            "training_validation": {"ok": validation_ok, "error": validation_error},
            "india_usability": measure_india_field_usability(df, quarantine_ids=q_ids),
            "genuine_timestamped_pre_cutoff_observations": 0,
        })
    elif "open_label_status" in df.columns and "ipo_id" in df.columns:
        ld = pd.to_datetime(df["listing_date"], errors="coerce") if "listing_date" in df.columns else pd.Series(pd.NaT, index=df.index)
        info.update({
            "kind": "label_quarantine",
            "unique_ipos": int(df["ipo_id"].nunique()),
            "market_counts": (
                {str(k): int(v) for k, v in df["market"].astype(str).value_counts().items()}
                if "market" in df.columns
                else {}
            ),
            "status_counts": {str(k): int(v) for k, v in df["open_label_status"].astype(str).value_counts().items()},
            "reason_counts": (
                {str(k): int(v) for k, v in df["open_label_reason"].astype(str).value_counts().items()}
                if "open_label_reason" in df.columns
                else {}
            ),
            "date_range": {
                "listing_date_min": _iso_date_str(ld.min()),
                "listing_date_max": _iso_date_str(ld.max()),
            },
        })
    elif {"date", "symbol", "close"} <= set(col_names):
        dt = pd.to_datetime(df["date"], errors="coerce")
        info.update({
            "kind": "market_indices",
            "symbols": sorted(df["symbol"].dropna().astype(str).unique().tolist()),
            "symbol_counts": {str(k): int(v) for k, v in df["symbol"].astype(str).value_counts().items()},
            "date_range": {
                "date_min": _iso_date_str(dt.min()),
                "date_max": _iso_date_str(dt.max()),
            },
        })
    else:
        info["kind"] = "other_parquet"

    return info


def _inspect_raw_dir(raw_dir: Path) -> dict[str, Any]:
    expected_subdirs = ("nse", "chittorgarh", "gmp", "hf_indian_ipo", "kaggle", "iposcoop")
    seen_names: list[str] = list(expected_subdirs)
    if raw_dir.is_dir():
        for child in sorted(raw_dir.iterdir()):
            if child.is_dir() and child.name not in seen_names:
                seen_names.append(child.name)

    results: dict[str, Any] = {}
    for name in seen_names:
        sub = raw_dir / name
        if not sub.is_dir():
            results[name] = {
                "exists": False,
                "file_count": 0,
                "total_bytes": 0,
                "date_bounds": None,
                "excluded_historical_artifact": name == "gmp",
            }
            continue

        files = sorted(p for p in sub.rglob("*") if p.is_file())
        total_bytes = int(sum(p.stat().st_size for p in files))
        mtimes = [
            datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            for p in files
        ]
        entry: dict[str, Any] = {
            "exists": True,
            "file_count": len(files),
            "total_bytes": total_bytes,
            "date_bounds": {
                "mtime_min_utc": min(mtimes) if mtimes else None,
                "mtime_max_utc": max(mtimes) if mtimes else None,
            },
            "excluded_historical_artifact": name == "gmp",
        }
        if name == "nse":
            bid_files = [p.name for p in files if p.name.startswith("bid-")]
            entry["bid_file_count"] = len(bid_files)
            entry["other_files"] = sorted(p.name for p in files if not p.name.startswith("bid-"))
            entry["notes"] = "Local-only NSE JSON snapshots (recent/fixture captures, not multi-year archive)."
        elif name == "chittorgarh":
            entry["html_count"] = sum(1 for p in files if p.suffix.lower() == ".html")
            entry["notes"] = "Local-only Chittorgarh HTML captures (recent/fixture captures, not multi-year archive)."
        elif name == "gmp":
            subdirs_info: dict[str, Any] = {}
            all_fn_ts: list[str] = []
            for child in sorted(sub.iterdir()):
                if not child.is_dir():
                    continue
                cfiles = sorted(p for p in child.iterdir() if p.is_file())
                fn_ts = [m.group(1) for p in cfiles if (m := _GMP_TS_RE.search(p.name))]
                all_fn_ts.extend(fn_ts)
                subdirs_info[child.name] = {
                    "file_count": len(cfiles),
                    "total_bytes": int(sum(p.stat().st_size for p in cfiles)),
                    "filename_timestamp_min": min(fn_ts) if fn_ts else None,
                    "filename_timestamp_max": max(fn_ts) if fn_ts else None,
                }
            entry["subdirectories"] = subdirs_info
            entry["date_bounds"]["filename_timestamp_min"] = min(all_fn_ts) if all_fn_ts else None
            entry["date_bounds"]["filename_timestamp_max"] = max(all_fn_ts) if all_fn_ts else None
            entry["notes"] = "Retired Task 03 GMP artifacts — inventoried for audit completeness only; strictly excluded from features/models."
        results[name] = entry
    return results


def _inspect_sqlite_stores(config_dir: Path) -> dict[str, Any]:
    store_names = (
        "state.sqlite",
        "observation_store.sqlite",
        filing_import.DB_NAME,
        "research_ledger.sqlite",
        "outcomes.sqlite",
        "shadow_scheduler.sqlite",
    )
    stores: dict[str, Any] = {}

    for name in store_names:
        db_path = config_dir / name
        if not db_path.exists():
            stores[name] = {"exists": False, "read_only": True, "tables": {}}
            continue

        conn = open_sqlite_readonly(db_path)
        if conn is None:
            stores[name] = {
                "exists": True,
                "readable": False,
                "read_only": True,
                "error": "unable to open read-only snapshot (missing -shm for active WAL or invalid file)",
            }
            continue

        with closing(conn):
            table_names = [
                str(r[0])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
            ]
            table_counts = {
                t: int(conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0])
                for t in table_names
            }
            entry: dict[str, Any] = {
                "exists": True,
                "readable": True,
                "read_only": True,
                "size_bytes": int(db_path.stat().st_size),
                "sha256": sha256_file(db_path),
                "tables": table_counts,
            }

            if name == "state.sqlite" and snapshots.TABLE in table_counts:
                cols = {str(r[1]) for r in conn.execute(f"PRAGMA table_info({snapshots.TABLE})").fetchall()}
                has_prov = "timestamp_provenance" in cols
                has_obs = "observed_at_utc" in cols
                ts_expr = "COALESCE(observed_at_utc, taken_at)" if has_obs else "taken_at"
                row = conn.execute(
                    f"SELECT COUNT(*), COUNT(DISTINCT ipo_id), MIN({ts_expr}), MAX({ts_expr}) FROM {snapshots.TABLE}"
                ).fetchone()
                prov_counts: dict[str, int] = {}
                event_counts: dict[str, int] = {}
                provider_counts: dict[str, int] = {}
                genuine_pre_cutoff = 0
                if has_prov:
                    prov_counts = {
                        str(r[0]): int(r[1])
                        for r in conn.execute(
                            f"SELECT timestamp_provenance, COUNT(*) FROM {snapshots.TABLE} GROUP BY timestamp_provenance"
                        ).fetchall()
                    }
                    event_counts = {
                        str(r[0]): int(r[1])
                        for r in conn.execute(
                            f"SELECT event_kind, COUNT(*) FROM {snapshots.TABLE} GROUP BY event_kind"
                        ).fetchall()
                    }
                    provider_counts = {
                        str(r[0]): int(r[1])
                        for r in conn.execute(
                            f"SELECT provider, COUNT(*) FROM {snapshots.TABLE} GROUP BY provider"
                        ).fetchall()
                    }
                    genuine_pre_cutoff = int(
                        conn.execute(
                            f"SELECT COUNT(*) FROM {snapshots.TABLE} "
                            "WHERE timestamp_provenance != 'legacy_unknown' AND event_kind != 'legacy'"
                        ).fetchone()[0]
                    )
                entry.update({
                    "snapshot_rows": int(row[0]),
                    "unique_ipos": int(row[1]),
                    "observed_at_min_utc": row[2],
                    "observed_at_max_utc": row[3],
                    "provenance_counts": prov_counts,
                    "event_kind_counts": event_counts,
                    "provider_counts": provider_counts,
                    "timestamped_nonlegacy_snapshot_rows": genuine_pre_cutoff,
                    "genuine_timestamped_pre_cutoff_observations": 0,
                    "pre_cutoff_assessment_reason": "unavailable_without_issue_prediction_cutoffs",
                    "schema_version": (
                        int(conn.execute(f"SELECT COALESCE(MAX(version), 0) FROM {snapshots.MIGRATIONS_TABLE}").fetchone()[0])
                        if snapshots.MIGRATIONS_TABLE in table_counts
                        else 1
                    ),
                })

            elif name == "observation_store.sqlite":
                status_info = observation_store.status(db_path=db_path)
                hist_rows = observation_store.history(db_path=db_path)
                genuine_obs = 0
                for raw_obs in hist_rows:
                    rec = coerce_observation_record(raw_obs)
                    if rec.acquisition_mode != "live_http" or rec.evidence_class not in (
                        "verified_exchange_timestamped", "verified_consolidated_timestamped"
                    ):
                        continue
                    try:
                        src = ensure_aware_utc(rec.source_time_utc, name="source_time_utc")
                        avail = ensure_aware_utc(rec.available_at_utc, name="available_at_utc")
                    except (TypeError, ValueError):
                        continue
                    if src is not None and avail is not None and src <= avail:
                        genuine_obs += 1
                entry.update({
                    "observation_rows": status_info.get("row_count", 0),
                    "cycle_count": status_info.get("cycle_count", 0),
                    "providers": status_info.get("providers", []),
                    "provider_overview": status_info.get("provider_overview", {}),
                    "genuine_timestamped_observations": int(genuine_obs),
                    "genuine_timestamped_pre_cutoff_observations": 0,
                    "pre_cutoff_assessment_reason": "unavailable_without_issue_prediction_cutoffs",
                })

            elif name == filing_import.DB_NAME and "filings" in table_counts:
                rows = [json.loads(r[0]) for r in conn.execute("SELECT record_json FROM filings").fetchall()]
                ipo_ids = sorted({str(r.get("ipo_id", "")) for r in rows if r.get("ipo_id")})
                pub_times = [str(r["published_at"]) for r in rows if r.get("published_at")]
                avail_times = [str(r["available_at"]) for r in rows if r.get("available_at")]
                by_type: dict[str, int] = {}
                verified_count = 0
                for r in rows:
                    ft = str(r.get("filing_type") or "unknown")
                    by_type[ft] = by_type.get(ft, 0) + 1
                    if r.get("pdf_contents_independently_verified"):
                        verified_count += 1
                entry.update({
                    "filing_revisions": len(rows),
                    "unique_ipos": len(ipo_ids),
                    "filing_types": by_type,
                    "independently_verified_count": verified_count,
                    "published_at_min_utc": min(pub_times) if pub_times else None,
                    "published_at_max_utc": max(pub_times) if pub_times else None,
                    "available_at_min_utc": min(avail_times) if avail_times else None,
                    "available_at_max_utc": max(avail_times) if avail_times else None,
                })

            elif name == "outcomes.sqlite":
                obs_cnt = table_counts.get("outcome_observations", 0)
                ev_cnt = table_counts.get("listing_outcome_events", 0)
                q_cnt = table_counts.get("listing_outcome_quarantine", 0)
                entry.update({
                    "outcome_observations": obs_cnt,
                    "listing_outcome_events": ev_cnt,
                    "listing_outcome_quarantine": q_cnt,
                })

        stores[name] = entry

    return stores


def _inspect_backups(config_dir: Path) -> dict[str, Any]:
    bak_dir = config_dir / "backups"
    if not bak_dir.is_dir():
        return {"exists": False, "file_count": 0, "total_bytes": 0, "files": []}
    files: list[dict[str, Any]] = []
    total_bytes = 0
    for p in sorted(bak_dir.rglob("*")):
        if not p.is_file():
            continue
        sz = int(p.stat().st_size)
        total_bytes += sz
        files.append({
            "relative_path": str(p.relative_to(bak_dir)),
            "size_bytes": sz,
            "sha256": sha256_file(p),
        })
    return {
        "exists": True,
        "file_count": len(files),
        "total_bytes": total_bytes,
        "files": files,
    }


def _inspect_manifests_and_reports(processed_dir: Path) -> dict[str, Any]:
    json_files: dict[str, Any] = {}
    md_files: dict[str, Any] = {}
    if not processed_dir.is_dir():
        return {"json_manifests": json_files, "markdown_reports": md_files}

    for p in sorted(processed_dir.glob("*.json")):
        if not p.is_file():
            continue
        payload = json.loads(p.read_text(encoding="utf-8"))
        summary: dict[str, Any] = {
            "filename": p.name,
            "size_bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }
        if isinstance(payload, dict):
            for key in (
                "manifest_version",
                "audit_policy_version",
                "dataset_schema_version",
                "dataset_version",
                "parquet_file",
                "parquet_sha256",
                "data_hash",
                "row_count",
                "clean_open_count",
                "verified_flat_count",
                "clean_close_count",
                "quarantine_count",
                "gmp_retired",
                "raw_inputs_available",
                "audited_at_utc",
                "generated_at_utc",
            ):
                if key in payload:
                    summary[key] = payload[key]
        json_files[p.name] = summary

    for p in sorted(processed_dir.glob("*.md")):
        if p.is_file():
            md_files[p.name] = {
                "filename": p.name,
                "size_bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            }
    return {"json_manifests": json_files, "markdown_reports": md_files}


def inventory_historical_sources(
    *,
    processed_dir: Path | None = None,
    raw_dir: Path | None = None,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Inspect all local processed, raw, backup, and SQLite data sources strictly read-only.

    Makes zero network calls and never modifies any file or database.
    """
    proc = Path(processed_dir) if processed_dir is not None else config.PROCESSED
    raw = Path(raw_dir) if raw_dir is not None else config.RAW
    cfg = Path(config_dir) if config_dir is not None else config.CONFIG_DIR

    parquets: dict[str, Any] = {}
    if proc.is_dir():
        for p in sorted(proc.glob("*.parquet")):
            if p.is_file():
                parquets[p.name] = _inspect_parquet(p)

    manifests_and_reports = _inspect_manifests_and_reports(proc)
    backups = _inspect_backups(cfg)
    raw_sources = _inspect_raw_dir(raw)
    sqlite_stores = _inspect_sqlite_stores(cfg)

    genuine_obs_total = int(
        sqlite_stores.get("state.sqlite", {}).get("genuine_timestamped_pre_cutoff_observations", 0)
        + sqlite_stores.get("observation_store.sqlite", {}).get("genuine_timestamped_pre_cutoff_observations", 0)
    )

    primary_ipo = parquets.get("ipos.audited-v2.parquet") or parquets.get("ipos.parquet") or {}
    india_usability = dict(primary_ipo.get("india_usability", {}))
    india_usability["genuine_timestamped_pre_cutoff_observations"] = genuine_obs_total
    india_usability["genuine_timestamped_observations"] = int(
        sqlite_stores.get("observation_store.sqlite", {}).get("genuine_timestamped_observations", 0)
    )
    india_usability["pre_cutoff_assessment_reason"] = "unavailable_without_issue_prediction_cutoffs"
    india_usability["legacy_unknown_snapshot_rows"] = int(
        sqlite_stores.get("state.sqlite", {}).get("provenance_counts", {}).get("legacy_unknown", 0)
    )
    india_usability["operator_imported_filings"] = int(
        sqlite_stores.get(filing_import.DB_NAME, {}).get("filing_revisions", 0)
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "audit_policy_version": AUDIT_POLICY_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "read_only": True,
        "network_calls": 0,
        "processed_parquets": parquets,
        "manifests_and_reports": manifests_and_reports,
        "backups": backups,
        "raw_sources": raw_sources,
        "sqlite_stores": sqlite_stores,
        "india_usability_summary": india_usability,
        "provenance_and_licensing": PROVENANCE_AND_LICENSING,
    }
