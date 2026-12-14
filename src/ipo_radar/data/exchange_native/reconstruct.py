"""Historical India IPO evidence reconstruction for Task 09A.1.

Reconciles the consolidated audited historical table (`ipos.audited-v2.parquet`),
quarantine ledger (`label_quarantine.parquet`), and private local SQLite stores
into separated `HistoricalIssueRecord`, `OutcomeLabel`, and `QuarantineRecord`
contracts while preserving verified flat returns (`verified_flat`), rejecting
retired GMP columns and unverified zeros, keeping missing labels as `None`, and
never backdating observation availability timestamps.
"""
from __future__ import annotations

import json
import math
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ipo_radar import config
from ipo_radar.data.exchange_native.contracts import (
    DATASET_VERSION,
    EVIDENCE_CLASSES,
    SCHEMA_VERSION,
    UTC,
    HistoricalIssueRecord,
    OutcomeLabel,
    QuarantineRecord,
    ensure_aware_utc,
)
from ipo_radar.data.exchange_native.inventory import INDIA_MARKETS, open_sqlite_readonly
from ipo_radar.data.label_audit import (
    AUDIT_POLICY_VERSION,
    DISALLOWED_OPEN_LABEL_STATUSES,
    META_AUDITED_AT,
    META_POLICY_VERSION,
    STATUS_DISPUTED,
    STATUS_DUPLICATE,
    STATUS_INVALID_DENOMINATOR,
    STATUS_MISSING_PRICE,
    STATUS_PLACEHOLDER_ZERO,
    STATUS_UNRESOLVED,
    STATUS_VALID_NONZERO,
    STATUS_VERIFIED_FLAT,
    TrainingInputError,
    read_parquet_audit_metadata,
    select_primary_exchange,
    sha256_file,
    valid_open_label_mask,
    validate_training_parquet,
)
from ipo_radar.live import filing_import, keys, observation_store, snapshots
from ipo_radar.model.cutoffs import listing_outcome_available_utc
from ipo_radar.schema import SUB_COLS, SUB_DAY_COLS


def _finite_float(val: object) -> float | None:
    if val is None or val is pd.NA or val is pd.NaT:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _clean_str(val: object) -> str | None:
    if val is None or val is pd.NA:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    s = str(val).strip()
    return s if s else None


def _iso_date(val: object) -> str | None:
    if val is None or val is pd.NaT or val is pd.NA:
        return None
    ts = pd.to_datetime(val, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.strftime("%Y-%m-%d")


def _reject_gmp_columns(columns: list[str], source_label: str) -> None:
    gmp_cols = [c for c in columns if "gmp" in c.lower()]
    if gmp_cols:
        raise TrainingInputError(
            f"{source_label} contains retired GMP column(s) {gmp_cols}; GMP features are strictly excluded"
        )


def _sanitized_raw_fields(row: pd.Series) -> dict[str, Any]:
    """Extract GMP-free, JSON-safe non-label structural/subscription context fields."""
    fields: dict[str, Any] = {}
    company = _clean_str(row.get("company"))
    if company is not None:
        fields["company"] = company
        fields["normalized_company_key"] = keys.company_key(company)
    for col in ("symbol", "sector", "currency", "source_url"):
        v = _clean_str(row.get(col))
        if v is not None:
            fields[col] = v
    for col in (
        "issue_price",
        "price_low",
        "price_high",
        "lot_size",
        "issue_size_m",
        "fresh_issue_pct",
        "ofs_pct",
        *SUB_COLS,
        *SUB_DAY_COLS,
    ):
        if col in row.index:
            fv = _finite_float(row.get(col))
            if fv is not None:
                fields[col] = fv
    return fields


def _has_daywise_sub(row: pd.Series) -> bool:
    for col in SUB_DAY_COLS:
        if col in row.index and _finite_float(row.get(col)) is not None:
            return True
    return False


def _load_quarantine_map(
    quarantine_path: Path | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, int]], str | None]:
    if quarantine_path is None or not quarantine_path.is_file():
        return {}, {}, None
    q_schema = pq.read_schema(quarantine_path)
    _reject_gmp_columns(list(q_schema.names), str(quarantine_path))
    q_sha = sha256_file(quarantine_path)
    q_df = pd.read_parquet(quarantine_path)

    by_id: dict[str, dict[str, Any]] = {}
    non_india_counts: dict[str, dict[str, int]] = {}
    for _, qrow in q_df.iterrows():
        iid = str(qrow.get("ipo_id") or "")
        mkt = str(qrow.get("market") or "")
        st = str(qrow.get("open_label_status") or "")
        if mkt not in INDIA_MARKETS:
            mkt_bucket = non_india_counts.setdefault(mkt, {})
            mkt_bucket[st] = mkt_bucket.get(st, 0) + 1
            continue
        if iid:
            by_id[iid] = qrow.to_dict()
    return by_id, non_india_counts, q_sha


def _detect_duplicate_conflicts(india_df: pd.DataFrame) -> set[str]:
    """Identify any `ipo_id` appearing multiple times with conflicting terms or outcomes."""
    if not len(india_df):
        return set()
    counts = india_df["ipo_id"].astype(str).value_counts()
    dup_ids = [iid for iid, cnt in counts.items() if cnt > 1]
    conflicts: set[str] = set()
    check_cols = [c for c in ("issue_price", "listing_date", "list_open_gain_pct", "list_close_gain_pct") if c in india_df.columns]
    for iid in dup_ids:
        sub = india_df[india_df["ipo_id"].astype(str) == iid]
        for col in check_cols:
            vals = sub[col].dropna().astype(str).unique().tolist()
            if len(vals) > 1:
                conflicts.add(iid)
                break
    return conflicts


def _reconstruct_sqlite_supplemental(
    config_dir: Path,
    as_of_dt: datetime | None,
) -> tuple[list[HistoricalIssueRecord], dict[str, str]]:
    """Read legacy snapshot, observation store, and filing import SQLite ledgers read-only."""
    records: list[HistoricalIssueRecord] = []
    fingerprints: dict[str, str] = {}

    # 1. state.sqlite (snapshots)
    state_db = config_dir / "state.sqlite"
    if state_db.is_file():
        conn = open_sqlite_readonly(state_db)
        if conn is not None:
            fingerprints["state.sqlite"] = sha256_file(state_db)
            with closing(conn):
                has_tbl = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                    (snapshots.TABLE,),
                ).fetchone()
                if has_tbl:
                    cols = {str(r[1]) for r in conn.execute(f"PRAGMA table_info({snapshots.TABLE})").fetchall()}
                    select_cols = [
                        c
                        for c in (
                            "ipo_id",
                            "day",
                            "taken_at",
                            "category",
                            "value",
                            "source",
                            "exchange",
                            "provider",
                            "observed_at_utc",
                            "session_date_ist",
                            "timestamp_provenance",
                            "event_kind",
                        )
                        if c in cols
                    ]
                    rows = conn.execute(f"SELECT {', '.join(select_cols)} FROM {snapshots.TABLE} ORDER BY rowid").fetchall()
                    for row in rows:
                        rd = dict(row)
                        raw_ts = rd.get("observed_at_utc") or rd.get("taken_at")
                        avail_dt = ensure_aware_utc(raw_ts, default_tz=UTC, name="snapshot_ts")
                        if as_of_dt is not None and avail_dt is not None and avail_dt > as_of_dt:
                            continue
                        prov = str(rd.get("timestamp_provenance") or "legacy_unknown")
                        ev_kind = str(rd.get("event_kind") or "legacy")
                        provider = str(rd.get("provider") or rd.get("source") or "unknown")
                        if prov == "legacy_unknown" or ev_kind == "legacy":
                            ev_class = "legacy_unknown"
                        elif provider in ("nse", "bse"):
                            ev_class = "verified_exchange_timestamped"
                        elif provider == "chittorgarh":
                            ev_class = "verified_consolidated_timestamped"
                        else:
                            ev_class = "historical_timestamp_unknown"
                        assert ev_class in EVIDENCE_CLASSES
                        sel_ex, _ = select_primary_exchange(rd.get("exchange"))
                        records.append(
                            HistoricalIssueRecord(
                                canonical_ipo_id=str(rd["ipo_id"]),
                                source=provider,
                                source_dataset="state.sqlite",
                                market="IN_MAIN",
                                exchange=_clean_str(rd.get("exchange")),
                                selected_exchange=sel_ex or None,
                                open_date=None,
                                close_date=None,
                                listing_date=None,
                                evidence_class=ev_class,
                                first_available_utc=avail_dt.isoformat() if avail_dt is not None else None,
                                file_sha256=fingerprints["state.sqlite"],
                                raw_fields={
                                    "category": rd.get("category"),
                                    "value": _finite_float(rd.get("value")),
                                    "session_date_ist": rd.get("session_date_ist") or rd.get("day"),
                                    "timestamp_provenance": prov,
                                    "event_kind": ev_kind,
                                },
                            )
                        )

    # 2. observation_store.sqlite
    obs_db = config_dir / "observation_store.sqlite"
    if obs_db.is_file():
        fingerprints["observation_store.sqlite"] = sha256_file(obs_db)
        for obs in observation_store.history(db_path=obs_db, as_of=as_of_dt):
            src_dt = ensure_aware_utc(obs.get("source_time"), default_tz=UTC, name="obs_source_time")
            obs_dt = ensure_aware_utc(obs.get("observed_at_utc"), default_tz=UTC, name="obs_observed_at")
            avail_candidates = [dt for dt in (src_dt, obs_dt) if dt is not None]
            avail_dt = max(avail_candidates) if avail_candidates else None
            if as_of_dt is not None and avail_dt is not None and avail_dt > as_of_dt:
                continue
            provider = str(obs.get("provider") or "unknown")
            acq = str(obs.get("acquisition_mode") or "unknown")
            from .subscriptions import coerce_observation_record

            ev_class = coerce_observation_record(obs).evidence_class
            assert ev_class in EVIDENCE_CLASSES
            sel_ex, _ = select_primary_exchange(obs.get("exchange"))
            records.append(
                HistoricalIssueRecord(
                    canonical_ipo_id=str(obs["ipo_id"]),
                    source=provider,
                    source_dataset="observation_store.sqlite",
                    market=str(obs.get("segment") or "IN_MAIN"),
                    exchange=_clean_str(obs.get("exchange")),
                    selected_exchange=sel_ex or None,
                    open_date=None,
                    close_date=None,
                    listing_date=None,
                    evidence_class=ev_class,
                    first_available_utc=avail_dt.isoformat() if avail_dt is not None else None,
                    file_sha256=fingerprints["observation_store.sqlite"],
                    raw_fields={
                        "category": obs.get("category"),
                        "value": _finite_float(obs.get("value")),
                        "semantic_scope": obs.get("semantic_scope"),
                        "acquisition_mode": acq,
                        "source_time_utc": src_dt.isoformat() if src_dt else None,
                    },
                )
            )

    # 3. filing_import.sqlite
    filing_db = config_dir / filing_import.DB_NAME
    if filing_db.is_file():
        conn = open_sqlite_readonly(filing_db)
        if conn is not None:
            fingerprints[filing_import.DB_NAME] = sha256_file(filing_db)
            with closing(conn):
                has_tbl = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='filings'"
                ).fetchone()
                if has_tbl:
                    rows = conn.execute("SELECT record_json FROM filings ORDER BY ipo_id, revision").fetchall()
                    for (rec_json,) in rows:
                        rec = json.loads(rec_json)
                        pub_dt = ensure_aware_utc(rec.get("published_at"), name="filing_published_at")
                        recv_dt = ensure_aware_utc(rec.get("received_at"), name="filing_received_at")
                        avail_dt_raw = ensure_aware_utc(rec.get("available_at"), name="filing_available_at")
                        avail_candidates = [dt for dt in (pub_dt, recv_dt, avail_dt_raw) if dt is not None]
                        avail_dt = max(avail_candidates) if avail_candidates else None
                        if as_of_dt is not None and avail_dt is not None and avail_dt > as_of_dt:
                            continue
                        ev_class = (
                            "verified_preissue_filing"
                            if rec.get("pdf_contents_independently_verified")
                            else "local_operator_import"
                        )
                        assert ev_class in EVIDENCE_CLASSES
                        terms = rec.get("issue_terms") or {}
                        records.append(
                            HistoricalIssueRecord(
                                canonical_ipo_id=str(rec["ipo_id"]),
                                source="local_filing_import",
                                source_dataset=filing_import.DB_NAME,
                                market="IN_MAIN",
                                exchange=None,
                                selected_exchange=None,
                                open_date=_clean_str((terms.get("open_date") or {}).get("value")),
                                close_date=_clean_str((terms.get("close_date") or {}).get("value")),
                                listing_date=_clean_str((terms.get("listing_date") or {}).get("value")),
                                evidence_class=ev_class,
                                first_available_utc=avail_dt.isoformat() if avail_dt is not None else None,
                                file_sha256=fingerprints[filing_import.DB_NAME],
                                raw_fields={
                                    "issuer_name": rec.get("issuer_name"),
                                    "filing_type": rec.get("filing_type"),
                                    "revision": rec.get("revision"),
                                    "pdf_sha256": rec.get("sha256"),
                                    "pdf_contents_independently_verified": bool(
                                        rec.get("pdf_contents_independently_verified")
                                    ),
                                },
                            )
                        )

    return records, fingerprints


def reconstruct_historical_evidence(
    *,
    audited_parquet: Path | None = None,
    quarantine_parquet: Path | None = None,
    config_dir: Path | None = None,
    raw_dir: Path | None = None,
    as_of_utc: datetime | str | None = None,
) -> dict[str, Any]:
    """Reconstruct audited India historical IPO evidence strictly offline and read-only.

    Separates non-India markets (`US`, `HK`, `OTHER`), preserves `verified_flat` zeros,
    excludes retired GMP inputs and unverified/disputed/placeholder zeros, leaves missing
    labels as `None` (never `0.0`), assigns explicit `EVIDENCE_CLASSES`, and never
    backdates an observation's availability timestamp.
    """
    audited_path = Path(audited_parquet) if audited_parquet is not None else config.IPOS_PARQUET
    if not audited_path.is_file():
        raise FileNotFoundError(f"audited historical parquet missing at {audited_path}")

    q_path = (
        Path(quarantine_parquet)
        if quarantine_parquet is not None
        else (audited_path.parent / "label_quarantine.parquet")
    )
    cfg_dir = Path(config_dir) if config_dir is not None else config.CONFIG_DIR
    r_dir = Path(raw_dir) if raw_dir is not None else config.RAW
    as_of_dt = ensure_aware_utc(as_of_utc, default_tz=UTC, name="as_of_utc")

    schema = pq.read_schema(audited_path)
    _reject_gmp_columns(list(schema.names), str(audited_path))

    raw_meta = schema.metadata or {}
    if META_POLICY_VERSION in raw_meta:
        has_manifest = (audited_path.parent / "dataset_manifest.json").is_file()
        validate_training_parquet(audited_path, check_manifest=has_manifest)

    audit_meta = read_parquet_audit_metadata(audited_path)
    audited_at_utc = audit_meta.get(META_AUDITED_AT.decode("utf-8"))
    audited_sha256 = sha256_file(audited_path)

    df = pd.read_parquet(audited_path)
    _reject_gmp_columns([str(c) for c in df.columns], str(audited_path))
    required_cols = ("ipo_id", "market", "listing_date", "issue_price", "list_open_gain_pct")
    missing_req = [c for c in required_cols if c not in df.columns]
    if missing_req:
        raise TrainingInputError(f"{audited_path} is missing required column(s): {missing_req}")

    q_map, non_india_q_counts, q_sha256 = _load_quarantine_map(q_path if q_path.is_file() else None)

    # Global counts before jurisdiction separation
    global_valid_mask, _ = valid_open_label_mask(df)
    global_open_num = pd.to_numeric(df["list_open_gain_pct"], errors="coerce")
    global_close_num = (
        pd.to_numeric(df["list_close_gain_pct"], errors="coerce")
        if "list_close_gain_pct" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    global_clean_open_mask = global_open_num.notna() & np.isfinite(global_open_num) & pd.Series(global_valid_mask, index=df.index)
    if q_map:
        global_clean_open_mask &= ~df["ipo_id"].astype(str).isin(set(q_map))
    global_verified_flat_mask = global_clean_open_mask & (global_open_num == 0.0)
    global_clean_close_mask = global_close_num.notna() & np.isfinite(global_close_num)

    # Separate non-India markets
    india_mask = df["market"].astype(str).isin(INDIA_MARKETS)
    non_india_df = df.loc[~india_mask].copy()
    non_india_summary: dict[str, Any] = {}
    for mkt, sub in non_india_df.groupby(non_india_df["market"].astype(str), sort=True):
        m_open = global_clean_open_mask.loc[sub.index]
        m_close = global_clean_close_mask.loc[sub.index]
        non_india_summary[mkt] = {
            "rows": int(len(sub)),
            "unique_ipos": int(sub["ipo_id"].nunique()),
            "clean_open_labels": int(m_open.sum()),
            "clean_close_labels": int(m_close.sum()),
            "quarantined_by_status": non_india_q_counts.get(mkt, {}),
        }

    india_df = df.loc[india_mask].reset_index(drop=True)
    dup_conflict_ids = _detect_duplicate_conflicts(india_df)
    ind_valid_arr, ind_disp_arr = valid_open_label_mask(india_df)

    historical_records: list[HistoricalIssueRecord] = []
    outcome_labels: list[OutcomeLabel] = []
    quarantine_records: list[QuarantineRecord] = []
    quarantined_ids_emitted: set[str] = set()
    quarantined_by_status: dict[str, int] = {}

    seen_india_ids: set[str] = set()
    missing_price_count = 0
    invalid_denom_count = 0
    as_of_masked_count = 0

    for idx, row in india_df.iterrows():
        ipo_id = str(row["ipo_id"])
        if ipo_id in seen_india_ids:
            # Skip repeated row after first conflicting duplicate is quarantined
            continue
        seen_india_ids.add(ipo_id)

        market = str(row["market"])
        exchange_raw = _clean_str(row.get("exchange"))
        selected_exch_str, _ = select_primary_exchange(exchange_raw)
        selected_exch = selected_exch_str or None

        open_date_str = _iso_date(row.get("open_date"))
        close_date_str = _iso_date(row.get("close_date"))
        listing_date_str = _iso_date(row.get("listing_date"))

        issue_px = _finite_float(row.get("issue_price"))
        raw_open = _finite_float(row.get("list_open_gain_pct"))
        raw_close = _finite_float(row.get("list_close_gain_pct"))
        raw_high = _finite_float(row.get("list_high_gain_pct"))
        raw_low = _finite_float(row.get("list_low_gain_pct"))

        raw_status = _clean_str(row.get("open_label_status")) or ""
        raw_reason = _clean_str(row.get("open_label_reason")) or ""
        explicit_disputed = (
            bool(row.get("is_disputed"))
            if "is_disputed" in india_df.columns and pd.notna(row.get("is_disputed"))
            else False
        )
        q_entry = q_map.get(ipo_id)

        is_disputed = False
        is_quarantined = False
        clean_open: float | None = None

        if ipo_id in dup_conflict_ids:
            status = STATUS_DUPLICATE
            reason = "duplicate_conflicting_ipo_id"
            is_disputed = True
            is_quarantined = True
        elif explicit_disputed or raw_status == STATUS_DISPUTED:
            status = STATUS_DISPUTED
            reason = raw_reason or "disputed_open_outcome"
            is_disputed = True
            is_quarantined = True
        elif q_entry is not None and str(q_entry.get("open_label_status") or "") in DISALLOWED_OPEN_LABEL_STATUSES:
            status = str(q_entry["open_label_status"])
            reason = _clean_str(q_entry.get("open_label_reason")) or status
            is_disputed = status in (STATUS_DISPUTED, STATUS_UNRESOLVED)
            is_quarantined = True
        elif raw_status in DISALLOWED_OPEN_LABEL_STATUSES:
            status = raw_status
            reason = raw_reason or raw_status
            is_disputed = status in (STATUS_DISPUTED, STATUS_UNRESOLVED, STATUS_DUPLICATE)
            is_quarantined = status in (STATUS_DISPUTED, STATUS_UNRESOLVED, STATUS_PLACEHOLDER_ZERO, STATUS_DUPLICATE)
        elif issue_px is None or issue_px <= 0.0:
            status = STATUS_INVALID_DENOMINATOR
            reason = "issue_price_missing_or_not_positive"
            invalid_denom_count += 1
        elif raw_open is None:
            status = STATUS_MISSING_PRICE
            reason = raw_reason or "missing_listing_open"
            missing_price_count += 1
        elif raw_open < -100.0:
            status = STATUS_DISPUTED
            reason = "gain_below_minus_100"
            is_disputed = True
            is_quarantined = True
        elif raw_open == 0.0:
            if raw_status == STATUS_VERIFIED_FLAT and ind_valid_arr[idx]:
                status = STATUS_VERIFIED_FLAT
                reason = raw_reason or "verified_flat_open"
                clean_open = 0.0
            else:
                status = raw_status if raw_status in (STATUS_PLACEHOLDER_ZERO, STATUS_UNRESOLVED) else STATUS_UNRESOLVED
                reason = raw_reason or "unverified_exact_zero_open"
                is_disputed = status == STATUS_UNRESOLVED
                is_quarantined = True
        elif ind_valid_arr[idx]:
            status = STATUS_VALID_NONZERO
            reason = raw_reason or "nonzero_open_gain"
            clean_open = raw_open
        else:
            status = STATUS_DISPUTED
            reason = raw_reason or "failed_valid_open_label_mask"
            is_disputed = True
            is_quarantined = True

        def _valid_gain(val: float | None) -> float | None:
            if val is None or issue_px is None or issue_px <= 0.0 or val < -100.0:
                return None
            return val

        block_secondary_gains = status in (STATUS_DISPUTED, STATUS_DUPLICATE)
        clean_close = None if block_secondary_gains else _valid_gain(raw_close)
        clean_high = None if block_secondary_gains else _valid_gain(raw_high)
        clean_low = None if block_secondary_gains else _valid_gain(raw_low)

        avail_dt = listing_outcome_available_utc(listing_date_str)
        if as_of_dt is not None and avail_dt is not None and avail_dt > as_of_dt:
            clean_open = None
            clean_close = None
            clean_high = None
            clean_low = None
            status = STATUS_MISSING_PRICE
            reason = "not_yet_available_as_of"
            is_disputed = False
            is_quarantined = False
            outcome_avail_str = None
            as_of_masked_count += 1
        else:
            outcome_avail_str = avail_dt.isoformat() if avail_dt is not None else None

        if is_quarantined:
            ev_class = "quarantined"
            first_avail_utc = audited_at_utc
            quarantined_by_status[status] = quarantined_by_status.get(status, 0) + 1
            if ipo_id not in quarantined_ids_emitted:
                quarantined_ids_emitted.add(ipo_id)
                quarantine_records.append(
                    QuarantineRecord(
                        record_id=f"q:{ipo_id}",
                        canonical_ipo_id=ipo_id,
                        scope="outcome_label",
                        reason_code=status.upper(),
                        detail=reason,
                        source=_clean_str(row.get("source")) or audited_path.name,
                        quarantined_at_utc=audited_at_utc or (as_of_dt.isoformat() if as_of_dt else "unknown"),
                    )
                )
        elif open_date_str is None or close_date_str is None or _has_daywise_sub(row):
            ev_class = "historical_timestamp_unknown"
            first_avail_utc = None
        else:
            ev_class = "historical_final_only"
            first_avail_utc = audited_at_utc

        assert ev_class in EVIDENCE_CLASSES

        historical_records.append(
            HistoricalIssueRecord(
                canonical_ipo_id=ipo_id,
                source=_clean_str(row.get("source")) or "unknown",
                source_dataset=audited_path.name,
                market=market,
                exchange=exchange_raw,
                selected_exchange=selected_exch,
                open_date=open_date_str,
                close_date=close_date_str,
                listing_date=listing_date_str,
                evidence_class=ev_class,
                first_available_utc=first_avail_utc,
                file_sha256=audited_sha256,
                raw_fields=_sanitized_raw_fields(row),
            )
        )

        outcome_labels.append(
            OutcomeLabel(
                canonical_ipo_id=ipo_id,
                list_open_gain_pct=clean_open,
                list_close_gain_pct=clean_close,
                list_high_gain_pct=clean_high,
                list_low_gain_pct=clean_low,
                open_label_status=status,
                open_label_reason=reason,
                selected_exchange=selected_exch,
                is_disputed=is_disputed,
                is_quarantined=is_quarantined,
                outcome_available_utc=outcome_avail_str,
                label_source=audited_path.name,
            )
        )

    # Supplemental local SQLite evidence (strictly read-only, non-backdated)
    supplemental_records, sqlite_fingerprints = _reconstruct_sqlite_supplemental(cfg_dir, as_of_dt)

    # Evidence class counts across India historical records + supplemental records
    ev_counts_historical: dict[str, int] = {}
    for rec in historical_records:
        ev_counts_historical[rec.evidence_class] = ev_counts_historical.get(rec.evidence_class, 0) + 1

    ev_counts_supplemental: dict[str, int] = {}
    for rec in supplemental_records:
        ev_counts_supplemental[rec.evidence_class] = ev_counts_supplemental.get(rec.evidence_class, 0) + 1

    # India outcome summary from reconstructed OutcomeLabels
    mkt_by_id = {r.canonical_ipo_id: r.market for r in historical_records}
    ind_clean_open = sum(1 for o in outcome_labels if o.list_open_gain_pct is not None)
    ind_main_clean_open = sum(
        1 for o in outcome_labels if o.list_open_gain_pct is not None and mkt_by_id[o.canonical_ipo_id] == "IN_MAIN"
    )
    ind_sme_clean_open = sum(
        1 for o in outcome_labels if o.list_open_gain_pct is not None and mkt_by_id[o.canonical_ipo_id] == "IN_SME"
    )
    ind_verified_flat = sum(
        1 for o in outcome_labels if o.list_open_gain_pct == 0.0 and o.open_label_status == STATUS_VERIFIED_FLAT
    )
    ind_clean_close = sum(1 for o in outcome_labels if o.list_close_gain_pct is not None)
    ind_main_clean_close = sum(
        1 for o in outcome_labels if o.list_close_gain_pct is not None and mkt_by_id[o.canonical_ipo_id] == "IN_MAIN"
    )
    ind_sme_clean_close = sum(
        1 for o in outcome_labels if o.list_close_gain_pct is not None and mkt_by_id[o.canonical_ipo_id] == "IN_SME"
    )

    n_with_dates = sum(1 for r in historical_records if r.open_date is not None and r.close_date is not None)
    n_with_exchange = sum(1 for r in historical_records if r.selected_exchange is not None)
    n_genuine_ts = sum(
        1
        for r in supplemental_records
        if r.evidence_class in ("verified_exchange_timestamped", "verified_consolidated_timestamped", "verified_preissue_filing")
    )

    why_global_neq = [
        {
            "code": "NON_INDIA_JURISDICTION_EXCLUSION",
            "delta_rows": -int(len(non_india_df)),
            "delta_open_labels": -int((global_clean_open_mask & ~india_mask).sum()),
            "detail": (
                f"Excluded {len(non_india_df)} non-India rows (US/HK/OTHER) carrying "
                f"{int((global_clean_open_mask & ~india_mask).sum())} global clean open labels."
            ),
        },
        {
            "code": "MISSING_OR_QUARANTINED_INDIA_OPEN_LABELS",
            "delta_rows": 0,
            "delta_open_labels": -(len(historical_records) - ind_clean_open),
            "detail": (
                f"Among {len(historical_records)} India rows, {len(quarantine_records)} are quarantined "
                f"({quarantined_by_status}), {missing_price_count} lack listing open price, and "
                f"{invalid_denom_count} have invalid/missing issue price, leaving {ind_clean_open} clean India open labels."
            ),
        },
        {
            "code": "STATIC_ARCHIVE_LACKS_EXCHANGE_TIMESTAMPS",
            "detail": (
                f"Historical India parquet rows are static post-hoc summaries "
                f"({ev_counts_historical.get('historical_final_only', 0)} historical_final_only, "
                f"{ev_counts_historical.get('historical_timestamp_unknown', 0)} historical_timestamp_unknown, "
                f"{ev_counts_historical.get('quarantined', 0)} quarantined); genuine timestamped pre-cutoff "
                f"observations across local SQLite stores = {n_genuine_ts}."
            ),
        },
        {
            "code": "SCHEDULE_AND_EXCHANGE_TOKEN_GAPS",
            "detail": (
                f"Only {n_with_dates}/{len(historical_records)} India rows have both open_date and close_date for "
                f"cutoff construction, and only {n_with_exchange}/{len(historical_records)} have a resolved exchange token."
            ),
        },
    ]

    raw_availability = {
        sub: (r_dir / sub).is_dir() and any((r_dir / sub).rglob("*"))
        for sub in ("nse", "chittorgarh", "hf_indian_ipo", "kaggle")
    }
    raw_availability["gmp_excluded"] = (r_dir / "gmp").is_dir()

    source_fingerprints: dict[str, str] = {audited_path.name: audited_sha256}
    if q_sha256:
        source_fingerprints[q_path.name] = q_sha256
    source_fingerprints.update(sqlite_fingerprints)

    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_version": DATASET_VERSION,
        "audit_policy_version": AUDIT_POLICY_VERSION,
        "as_of_utc": as_of_dt.isoformat() if as_of_dt is not None else None,
        "read_only": True,
        "network_calls": 0,
        "historical_records": historical_records,
        "outcome_labels": outcome_labels,
        "quarantine_records": quarantine_records,
        "supplemental_evidence_records": supplemental_records,
        "non_india_summary": non_india_summary,
        "raw_source_availability": raw_availability,
        "source_fingerprints": source_fingerprints,
        "reconciliation": {
            "total_global_rows": int(len(df)),
            "global_clean_open_labels": int(global_clean_open_mask.sum()),
            "global_verified_flat_labels": int(global_verified_flat_mask.sum()),
            "global_clean_close_labels": int(global_clean_close_mask.sum()),
            "non_india_rows": int(len(non_india_df)),
            "non_india_clean_open_labels": int((global_clean_open_mask & ~india_mask).sum()),
            "non_india_clean_close_labels": int((global_clean_close_mask & ~india_mask).sum()),
            "india_rows": int(len(india_df)),
            "india_unique_ipos": len(historical_records),
            "india_mainboard_rows": sum(1 for r in historical_records if r.market == "IN_MAIN"),
            "india_sme_rows": sum(1 for r in historical_records if r.market == "IN_SME"),
            "india_clean_open_labels": ind_clean_open,
            "india_mainboard_clean_open": ind_main_clean_open,
            "india_sme_clean_open": ind_sme_clean_open,
            "india_verified_flat_labels": ind_verified_flat,
            "india_clean_close_labels": ind_clean_close,
            "india_mainboard_clean_close": ind_main_clean_close,
            "india_sme_clean_close": ind_sme_clean_close,
            "india_quarantined_rows": len(quarantine_records),
            "india_quarantined_by_status": quarantined_by_status,
            "india_missing_price_rows": missing_price_count,
            "india_invalid_denominator_rows": invalid_denom_count,
            "as_of_masked_outcomes": as_of_masked_count,
            "evidence_class_counts": ev_counts_historical,
            "supplemental_evidence_class_counts": ev_counts_supplemental,
            "why_global_labels_neq_exchange_native": why_global_neq,
        },
    }
