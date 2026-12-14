"""Task 09A.7 — Integrated exchange-native dataset materializer, atomic writer, and performance tracker.

Connects historical reconstruction (`09A.1`), entity identity reconciliation (`09A.2`),
point-in-time subscription features (`09A.3`), structural/fundamental filing features (`09A.4`),
independent data quality & leakage audits (`09A.5`), and variant coverage/readiness (`09A.6`)
into one deterministic, fail-closed pipeline writing exclusively to private research storage.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import tracemalloc
import uuid
from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any


def _log_progress(msg: str, *, enabled: bool) -> None:
    if enabled:
        sys.stderr.write(f"[task09a] {msg}\n")
        sys.stderr.flush()

import numpy as np
import pandas as pd

from ipo_radar import config
from ipo_radar.data import context as ctx_mod
from ipo_radar.data.exchange_native.contracts import (
    CODE_VERSION,
    DATASET_VARIANTS,
    DATASET_VERSION,
    SCHEMA_VERSION,
    CanonicalIPOIdentity,
    EligibilityDecision,
    FeatureProvenance,
    FilingEvidenceRecord,
    HistoricalIssueRecord,
    OutcomeLabel,
    PredictionCutoffSpec,
    QuarantineRecord,
    SourceObservationRecord,
    TrainingExample,
    default_task09a_root,
    deterministic_content_hash,
    ensure_aware_utc,
)
from ipo_radar.data.exchange_native.coverage import (
    evaluate_all_variants,
    evaluate_variant_coverage,
    extract_variant_split_records,
    build_chronological_splits,
)
from ipo_radar.data.exchange_native.fundamentals import (
    coerce_filing_record,
    extract_structural_and_fundamental_features,
    select_point_in_time_filing,
)
from ipo_radar.data.exchange_native.identity import reconcile_identities
from ipo_radar.data.exchange_native.inventory import inventory_historical_sources
from ipo_radar.data.exchange_native.leakage import PRE_CLOSE_WINDOWS, audit_leakage
from ipo_radar.data.exchange_native.manifest import (
    build_dataset_manifest,
    compute_table_content_digest,
    protected_artifact_hashes,
    validate_output_destination,
    verify_run_artifacts,
    write_private_json,
)
from ipo_radar.data.exchange_native.quality import audit_quality_with_quarantines
from ipo_radar.data.exchange_native.readiness import assess_all_variants, assess_training_readiness
from ipo_radar.data.exchange_native.reconstruct import reconstruct_historical_evidence
from ipo_radar.data.exchange_native.subscriptions import (
    coerce_observation_record,
    compute_subscription_features,
    resolve_prediction_windows,
)
from ipo_radar.data.label_audit import STATUS_VALID_NONZERO, STATUS_VERIFIED_FLAT, sha256_file
from ipo_radar.live import filing_import, observation_store
from ipo_radar.model import cutoffs, scheduler as MS

_STRUCTURAL_ALLOWED_FEATURES: tuple[str, ...] = (
    "issue_size_m",
    "lot_size",
    "fresh_issue_pct",
    "ofs_pct",
    "price_low",
    "price_high",
    "price_midpoint",
    "price_band_width_pct",
    "idx_ret_5d",
    "idx_ret_10d",
    "idx_ret_20d",
    "idx_vol_20d",
    "idx_drawdown_60d",
    "vix_level",
)

_BENCHMARK_EXTRA_FEATURES: tuple[str, ...] = (
    "sub_total",
    "sub_qib",
    "sub_nii",
    "sub_snii",
    "sub_bnii",
    "sub_retail",
    "sub_employee",
    "sub_shareholder",
)


def _is_synthetic_record(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        ev = str(obj.get("evidence_class") or "")
        acq = str(obj.get("acquisition_mode") or "")
        prov = obj.get("provenance") or {}
        return ev == "synthetic_fixture" or acq == "synthetic_fixture" or bool(isinstance(prov, Mapping) and prov.get("is_synthetic"))
    ev = str(getattr(obj, "evidence_class", "") or "")
    acq = str(getattr(obj, "acquisition_mode", "") or "")
    prov = getattr(obj, "provenance", None) or {}
    trans = str(getattr(obj, "transcription_mode", "") or "")
    return ev == "synthetic_fixture" or acq == "synthetic_fixture" or trans == "synthetic_fixture" or bool(
        isinstance(prov, Mapping) and prov.get("is_synthetic")
    )


def _norm_variant(variant: str) -> str:
    v = str(variant).strip().upper()
    if v not in DATASET_VARIANTS:
        raise ValueError(f"Unsupported dataset variant {variant!r}; expected one of {DATASET_VARIANTS}")
    return v


def _norm_market_filter(market: str | None) -> tuple[str, ...]:
    if market is None or str(market).strip().upper() in ("", "ALL"):
        return ("IN_MAIN", "IN_SME")
    m = str(market).strip().upper()
    if m not in ("IN_MAIN", "IN_SME"):
        raise ValueError(f"Unsupported market segment {market!r}; expected IN_MAIN, IN_SME, or ALL")
    return (m,)


def _load_private_observations(config_dir: Path, as_of_dt: datetime | None) -> list[SourceObservationRecord]:
    obs_db = config_dir / "observation_store.sqlite"
    if not obs_db.is_file():
        return []
    out: list[SourceObservationRecord] = []
    for raw in observation_store.history(db_path=obs_db, as_of=as_of_dt):
        rec = coerce_observation_record(raw)
        if not _is_synthetic_record(rec):
            out.append(rec)
    return out


def _load_private_filings(config_dir: Path, as_of_dt: datetime | None) -> list[FilingEvidenceRecord]:
    fdb = config_dir / filing_import.DB_NAME
    if not fdb.is_file():
        return []
    from ipo_radar.data.exchange_native.inventory import open_sqlite_readonly
    from contextlib import closing

    conn = open_sqlite_readonly(fdb)
    if conn is None:
        return []
    out: list[FilingEvidenceRecord] = []
    with closing(conn):
        has_tbl = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='filings'").fetchone()
        if not has_tbl:
            return []
        for (raw_json,) in conn.execute("SELECT record_json FROM filings ORDER BY ipo_id, revision"):
            raw = json.loads(raw_json)
            rec = coerce_filing_record(raw)
            if as_of_dt is not None:
                avail = ensure_aware_utc(rec.available_at_utc)
                pub = ensure_aware_utc(rec.published_at_utc)
                if (avail and avail > as_of_dt) or (pub and pub > as_of_dt):
                    continue
            if not _is_synthetic_record(rec):
                out.append(rec)
    return out


def _allowed_features_for_variant(variant: str, window: str) -> tuple[str, ...]:
    base = list(_STRUCTURAL_ALLOWED_FEATURES)
    if variant == "B_EXISTING_CONSOLIDATED_BENCHMARK" and window in ("close", "pre_listing"):
        base.extend(_BENCHMARK_EXTRA_FEATURES)
    elif variant in ("C_NSE_NATIVE", "D_BSE_NATIVE", "E_VERIFIED_CONSOLIDATED_EXCHANGE", "F_SUBSCRIPTION_TRAJECTORY"):
        base.extend([
            "sub_total", "sub_qib", "sub_nii", "sub_retail",
            "obs_valid_count", "obs_age_seconds",
        ])
    elif variant == "G_FUNDAMENTAL_MARKET_CONTEXT":
        base.extend([
            "revenue_m", "pat_m", "net_worth_m", "eps_inr", "roe_pct",
            "roce_pct", "debt_to_equity", "pe_ratio", "pb_ratio", "is_loss_making",
        ])
    return tuple(dict.fromkeys(base))


def _record_sort_key(rec: HistoricalIssueRecord) -> tuple[str, str, str, str]:
    return (
        rec.listing_date or "",
        rec.open_date or "",
        rec.canonical_ipo_id,
        rec.source_dataset,
    )


_ARCHIVAL_EVIDENCE_CLASSES = frozenset({
    "historical_timestamp_unknown",
    "historical_final_only",
    "legacy_unknown",
})


def _historical_to_identity_input(rec: HistoricalIssueRecord) -> dict[str, Any]:
    raw = rec.raw_fields
    is_archival = rec.evidence_class in _ARCHIVAL_EVIDENCE_CLASSES
    return {
        "record_id": rec.canonical_ipo_id,
        "ipo_id": rec.canonical_ipo_id,
        "canonical_ipo_id": rec.canonical_ipo_id,
        "company": raw.get("company") or rec.canonical_ipo_id,
        "issuer_name": raw.get("company") or rec.canonical_ipo_id,
        "nse_symbol": raw.get("symbol") or None,
        "exchange": rec.exchange or rec.selected_exchange,
        "open_date": rec.open_date,
        "close_date": rec.close_date,
        "listing_date": rec.listing_date,
        "market": rec.market,
        "source": rec.source,
        "available_at_utc": None if is_archival else rec.first_available_utc,
        "local_materialization_utc": rec.first_available_utc,
    }


def _finite(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def build_candidate_dataset(
    *,
    variant: str = "A_STRUCTURAL_BASELINE",
    market: str | None = None,
    window: str = "pre_open",
    as_of_utc: datetime | str | None = None,
    config_dir: Path | str | None = None,
    raw_dir: Path | str | None = None,
    audited_parquet: Path | str | None = None,
    quarantine_parquet: Path | str | None = None,
    indices_parquet: Path | str | None = None,
    observations: Sequence[SourceObservationRecord | Mapping[str, Any]] | None = None,
    filings: Sequence[FilingEvidenceRecord | Mapping[str, Any]] | None = None,
    reconstructed_override: Mapping[str, Any] | None = None,
    write: bool = False,
    output_dir: Path | str | None = None,
    progress: bool = False,
) -> dict[str, Any]:
    """Assemble and optionally atomically persist an isolated versioned Task 09A candidate dataset."""
    t_start = time.perf_counter()
    tracemalloc.start()
    try:
        norm_variant = _norm_variant(variant)
        markets_allowed = _norm_market_filter(market)
        as_of_dt = ensure_aware_utc(as_of_utc, name="as_of_utc") if as_of_utc is not None else None
        cfg_dir = Path(config_dir) if config_dir is not None else config.CONFIG_DIR
        r_dir = Path(raw_dir) if raw_dir is not None else config.RAW
        idx_path = Path(indices_parquet) if indices_parquet is not None else config.INDICES_PARQUET

        protected_before = protected_artifact_hashes(config_dir=cfg_dir)
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        cal = MS.load_market_calendar(config_dir=cfg_dir)
        inv = inventory_historical_sources(
            processed_dir=Path(audited_parquet).parent if audited_parquet is not None else config.PROCESSED,
            raw_dir=r_dir,
            config_dir=cfg_dir,
        )
        timings["inventory_s"] = round(time.perf_counter() - t0, 4)
        _log_progress(f"stage=inventory processed={len(inv.get('processed', []))} ({timings['inventory_s']}s)", enabled=progress)

        t0 = time.perf_counter()
        if reconstructed_override is not None:
            rec_out = dict(reconstructed_override)
        else:
            rec_out = reconstruct_historical_evidence(
                audited_parquet=audited_parquet,
                quarantine_parquet=quarantine_parquet,
                config_dir=cfg_dir,
                raw_dir=r_dir,
                as_of_utc=as_of_dt,
            )
        timings["reconstruction_s"] = round(time.perf_counter() - t0, 4)

        all_hist: list[HistoricalIssueRecord] = list(rec_out.get("historical_records") or [])
        all_labels: list[OutcomeLabel] = list(rec_out.get("outcome_labels") or [])
        base_quarantines: list[QuarantineRecord] = list(rec_out.get("quarantine_records") or [])

        # Strip any synthetic records (Test 61: synthetic fixtures never become genuine rows).
        filtered_hist: list[HistoricalIssueRecord] = []
        synthetic_quarantines: list[QuarantineRecord] = []
        for h in all_hist:
            if _is_synthetic_record(h) or h.market not in markets_allowed:
                if _is_synthetic_record(h):
                    synthetic_quarantines.append(
                        QuarantineRecord(
                            record_id=f"syn:{h.canonical_ipo_id}",
                            canonical_ipo_id=h.canonical_ipo_id,
                            scope="synthetic_fixture",
                            reason_code="synthetic_fixture_excluded",
                            detail="Synthetic fixture rows cannot enter genuine dataset builds.",
                            source=h.source,
                            quarantined_at_utc=(as_of_dt or datetime.now(timezone.utc)).isoformat(),
                        )
                    )
                continue
            filtered_hist.append(h)

        # Deterministic sorting ensures input-order independence (Test 48).
        filtered_hist.sort(key=_record_sort_key)
        labels_by_id: dict[str, OutcomeLabel] = {lb.canonical_ipo_id: lb for lb in all_labels}
        _log_progress(f"stage=reconstruct india_rows={len(filtered_hist)} ({timings['reconstruction_s']}s)", enabled=progress)

        # Reconcile identities deterministically
        t0 = time.perf_counter()
        id_inputs = [_historical_to_identity_input(h) for h in filtered_hist]
        identities, id_quarantines, id_summary = reconcile_identities(id_inputs, as_of_utc=as_of_dt)
        identity_by_id: dict[str, CanonicalIPOIdentity] = {}
        for ident in identities:
            identity_by_id[ident.canonical_ipo_id] = ident
            identity_by_id[ident.canonical_ipo_id.strip()] = ident
            ev = ident.evidence or {}
            for key_name in ("record_ids", "member_ids", "legacy_ipo_ids"):
                for member_id in ev.get(key_name) or ():
                    mid = str(member_id)
                    identity_by_id.setdefault(mid, ident)
                    identity_by_id.setdefault(mid.strip(), ident)
        timings["identity_s"] = round(time.perf_counter() - t0, 4)
        _log_progress(f"stage=identity unique_idents={len(identities)} ({timings['identity_s']}s)", enabled=progress)

        # Load private non-synthetic observations & filings (or overrides)
        raw_obs_inputs = list(observations) if observations is not None else _load_private_observations(cfg_dir, as_of_dt)
        obs_clean: list[SourceObservationRecord] = []
        for item in raw_obs_inputs:
            rec_o = coerce_observation_record(item)
            if _is_synthetic_record(rec_o):
                synthetic_quarantines.append(
                    QuarantineRecord(
                        record_id=f"syn_obs:{rec_o.observation_id}",
                        canonical_ipo_id=rec_o.canonical_ipo_id,
                        scope="synthetic_fixture",
                        reason_code="synthetic_fixture_excluded",
                        detail="Synthetic observation excluded from dataset build.",
                        source=rec_o.provider,
                        quarantined_at_utc=(as_of_dt or datetime.now(timezone.utc)).isoformat(),
                    )
                )
                continue
            if as_of_dt is not None:
                av = ensure_aware_utc(rec_o.available_at_utc)
                sr = ensure_aware_utc(rec_o.source_time_utc)
                if (av and av > as_of_dt) or (sr and sr > as_of_dt):
                    continue
            obs_clean.append(rec_o)

        obs_by_ipo: dict[str, list[SourceObservationRecord]] = {}
        for o in obs_clean:
            obs_by_ipo.setdefault(o.canonical_ipo_id, []).append(o)

        raw_filings_inputs = list(filings) if filings is not None else _load_private_filings(cfg_dir, as_of_dt)
        filings_clean: list[FilingEvidenceRecord] = []
        for fitem in raw_filings_inputs:
            rec_f = coerce_filing_record(fitem)
            if _is_synthetic_record(rec_f):
                continue
            filings_clean.append(rec_f)
        filings_by_ipo: dict[str, list[FilingEvidenceRecord]] = {}
        for fitem in filings_clean:
            filings_by_ipo.setdefault(fitem.canonical_ipo_id, []).append(fitem)

        # Load market index history ONCE and prepare O(log M) index cache
        t0 = time.perf_counter()
        indices_df: pd.DataFrame | None = None
        prepared_idx_cache: ctx_mod.PreparedIndexContext | None = None
        if idx_path.is_file():
            indices_df = ctx_mod.load_indices_with_private_cache(
                indices_path=idx_path,
                live_cache_path=cfg_dir / "live-cache" / ctx_mod.LIVE_INDEX_CACHE_FILENAME,
            )
            if indices_df is not None and not indices_df.empty:
                prepared_idx_cache = ctx_mod.prepare_point_in_time_index_cache(indices_df, holidays=cal.holidays)
        timings["index_prepare_s"] = round(time.perf_counter() - t0, 4)

        # Group member historical rows by reconciled canonical IPO cluster deterministically
        clusters: list[tuple[str, CanonicalIPOIdentity, list[HistoricalIssueRecord]]] = []
        cluster_idx: dict[str, int] = {}
        for h in filtered_hist:
            ident = identity_by_id.get(h.canonical_ipo_id) or identity_by_id.get(h.canonical_ipo_id.strip())
            if ident is None:
                continue
            cid = ident.canonical_ipo_id
            pos = cluster_idx.get(cid)
            if pos is None:
                cluster_idx[cid] = len(clusters)
                clusters.append((cid, ident, [h]))
            else:
                clusters[pos][2].append(h)

        # Feature engineering over deduplicated unique IPO events
        t0 = time.perf_counter()
        allowed_feats = _allowed_features_for_variant(norm_variant, window)
        examples: list[TrainingExample] = []
        total_clusters = len(clusters)
        for idx_pos, (canon_id, ident, members) in enumerate(clusters, 1):
            if progress and (idx_pos % 500 == 0 or idx_pos == total_clusters):
                _log_progress(f"stage=features progress={idx_pos}/{total_clusters}", enabled=progress)

            h = members[0]
            merged_raw: dict[str, Any] = {}
            merged_open = h.open_date or ident.open_date
            merged_close = h.close_date or ident.close_date
            merged_listing = h.listing_date or ident.listing_date
            merged_exch = h.selected_exchange
            any_quarantined = False
            best_lbl: OutcomeLabel | None = None
            for m in members:
                if m.evidence_class == "quarantined":
                    any_quarantined = True
                merged_open = merged_open or m.open_date
                merged_close = merged_close or m.close_date
                merged_listing = merged_listing or m.listing_date
                merged_exch = merged_exch or m.selected_exchange
                for rk, rv in (m.raw_fields or {}).items():
                    if rk not in merged_raw and rv is not None:
                        merged_raw[rk] = rv
                cand_lbl = labels_by_id.get(m.canonical_ipo_id)
                if cand_lbl is not None:
                    cand_clean = (not cand_lbl.is_quarantined) and (cand_lbl.open_label_status in (STATUS_VALID_NONZERO, STATUS_VERIFIED_FLAT))
                    best_clean = best_lbl is not None and (not best_lbl.is_quarantined) and (best_lbl.open_label_status in (STATUS_VALID_NONZERO, STATUS_VERIFIED_FLAT))
                    if best_lbl is None or (cand_clean and not best_clean):
                        best_lbl = cand_lbl

            raw = merged_raw
            h = HistoricalIssueRecord(
                canonical_ipo_id=canon_id,
                source=h.source,
                source_dataset=h.source_dataset,
                market=ident.market if ident.market in ("IN_MAIN", "IN_SME") else h.market,
                exchange=h.exchange,
                selected_exchange=merged_exch,
                open_date=merged_open,
                close_date=merged_close,
                listing_date=merged_listing,
                evidence_class=("quarantined" if any_quarantined else h.evidence_class),
                first_available_utc=h.first_available_utc,
                file_sha256=h.file_sha256,
                raw_fields=raw,
            )
            lbl = best_lbl or OutcomeLabel(
                canonical_ipo_id=canon_id,
                list_open_gain_pct=None,
                list_close_gain_pct=None,
                list_high_gain_pct=None,
                list_low_gain_pct=None,
                open_label_status="missing_price",
                open_label_reason="missing",
                selected_exchange=h.selected_exchange,
                is_disputed=False,
                is_quarantined=False,
                outcome_available_utc=None,
            )

            win_map = resolve_prediction_windows(
                h.open_date,
                h.close_date,
                h.listing_date,
                canonical_ipo_id=canon_id,
                holidays=cal.holidays,
                special_trading_days=cal.special_trading_days,
            )
            cutoff_spec: PredictionCutoffSpec = win_map.get(window) or PredictionCutoffSpec(
                canonical_ipo_id=canon_id,
                window=window,
                session_date_ist=None,
                cutoff_ist=None,
                cutoff_utc=None,
                bidding_days=None,
                available=False,
                skip_reason="window_unavailable",
            )

            # Market index context strictly before cutoff_utc (only when schedule available)
            mkt_ctx: dict[str, Any] = {f: None for f in ("idx_ret_5d", "idx_ret_10d", "idx_ret_20d", "idx_vol_20d", "idx_drawdown_60d", "vix_level")}
            context_as_of_iso: str | None = None
            context_avail_utc: str | None = None
            if cutoff_spec.available and cutoff_spec.cutoff_utc and indices_df is not None and not indices_df.empty:
                cpt_dt = ensure_aware_utc(cutoff_spec.cutoff_utc)
                pit = ctx_mod.point_in_time_context(
                    h.market,
                    indices=indices_df,
                    cutoff_utc=cpt_dt,
                    open_date=h.open_date,
                    holidays=cal.holidays,
                    special_trading_days=cal.special_trading_days,
                    prepared_cache=prepared_idx_cache,
                    include_filtered_df=False,
                )
                for mk in mkt_ctx:
                    mkt_ctx[mk] = _finite(pit.get(mk))
                c_as_of = pit.get("context_as_of")
                if c_as_of is not None:
                    context_as_of_iso = c_as_of.isoformat()
                    _, c_utc = cutoffs.ist_to_utc(c_as_of, ctx_mod._SYMBOL_SESSION_CLOSE["NIFTY50"][1])
                    context_avail_utc = c_utc.isoformat()

            p_low = _finite(raw.get("price_low"))
            p_high = _finite(raw.get("price_high"))
            p_mid = (p_low + p_high) / 2.0 if (p_low is not None and p_high is not None) else None
            p_width = (100.0 * (p_high - p_low) / p_low) if (p_low is not None and p_high is not None and p_low > 0) else None

            feats: dict[str, Any] = {col: None for col in allowed_feats}
            feats.update({
                "issue_size_m": _finite(raw.get("issue_size_m")),
                "lot_size": _finite(raw.get("lot_size")),
                "fresh_issue_pct": _finite(raw.get("fresh_issue_pct")),
                "ofs_pct": _finite(raw.get("ofs_pct")),
                "price_low": p_low,
                "price_high": p_high,
                "price_midpoint": p_mid,
                "price_band_width_pct": p_width,
                **mkt_ctx,
            })

            # Filing / fundamental overlay if verified local filings exist
            ipo_filings = filings_by_ipo.get(canon_id) or filings_by_ipo.get(h.canonical_ipo_id) or []
            filing_provenance: dict[str, FeatureProvenance] = {}
            has_verified_filing = False
            if cutoff_spec.available and cutoff_spec.cutoff_utc and ipo_filings:
                fsel = select_point_in_time_filing(ipo_filings, cutoff_utc=cutoff_spec.cutoff_utc, require_page_evidence=True)
                if fsel.filing is not None:
                    has_verified_filing = True
                    fext = extract_structural_and_fundamental_features(
                        fsel.filing, window=window, market=h.market, cutoff_utc=cutoff_spec.cutoff_utc
                    )
                    for fname, fval in fext.features.items():
                        if fname in feats:
                            feats[fname] = fval
                    filing_provenance = dict(fext.provenance)

            # Subscription features strictly gated by variant & window
            ipo_obs = obs_by_ipo.get(canon_id) or obs_by_ipo.get(h.canonical_ipo_id) or []
            sub_provenance: dict[str, FeatureProvenance] = {}
            has_verified_obs = False
            if norm_variant == "B_EXISTING_CONSOLIDATED_BENCHMARK" and window in ("close", "pre_listing"):
                for sc in _BENCHMARK_EXTRA_FEATURES:
                    feats[sc] = _finite(raw.get(sc))
            elif norm_variant in ("C_NSE_NATIVE", "D_BSE_NATIVE", "E_VERIFIED_CONSOLIDATED_EXCHANGE", "F_SUBSCRIPTION_TRAJECTORY") and cutoff_spec.available and cutoff_spec.cutoff_utc and ipo_obs:
                pref_scope = (
                    "nse_single_exchange" if norm_variant == "C_NSE_NATIVE"
                    else ("bse_exchange_only" if norm_variant == "D_BSE_NATIVE" else "consolidated")
                )
                sb = compute_subscription_features(
                    ipo_obs,
                    cutoff_utc=cutoff_spec.cutoff_utc,
                    canonical_ipo_id=canon_id,
                    window=window,
                    open_date=h.open_date,
                    close_date=h.close_date,
                    listing_date=h.listing_date,
                    holidays=cal.holidays,
                    special_trading_days=cal.special_trading_days,
                    preferred_scope=pref_scope,
                )
                has_verified_obs = sb.asof_result.accepted and len(sb.asof_result.accepted) > 0
                for col in ("sub_total", "sub_qib", "sub_nii", "sub_retail"):
                    scoped_key = f"sub_{pref_scope}_{col.replace('sub_', '')}"
                    if scoped_key in sb.features:
                        feats[col] = sb.features[scoped_key]
                for col in ("obs_valid_count", "obs_age_seconds"):
                    if col in sb.features:
                        feats[col] = sb.features[col]
                sub_provenance = dict(sb.provenance)

            # Eligibility evaluation (strictly fail-closed per variant semantics!)
            reasons: list[str] = []
            if h.evidence_class == "quarantined":
                reasons.append("quarantined_evidence")
            if ident.resolution_state in ("conflicting", "quarantined", "ambiguous"):
                reasons.append(f"identity_{ident.resolution_state}")
            if not cutoff_spec.available or not cutoff_spec.cutoff_utc:
                reasons.append(cutoff_spec.skip_reason or "missing_schedule")
            if not h.listing_date:
                reasons.append("missing_listing_date")
            if lbl.is_quarantined or lbl.open_label_status not in (STATUS_VALID_NONZERO, STATUS_VERIFIED_FLAT):
                reasons.append(f"ineligible_label:{lbl.open_label_status}")
            if norm_variant == "A_STRUCTURAL_BASELINE":
                has_price_ref = (
                    (feats["price_low"] is not None and feats["price_high"] is not None)
                    or (_finite(raw.get("issue_price")) is not None and float(raw.get("issue_price")) > 0)
                )
                if feats["issue_size_m"] is None or feats["lot_size"] is None or not has_price_ref:
                    reasons.append("missing_core_structure")
                if feats["idx_ret_5d"] is None or feats["idx_ret_20d"] is None or feats["idx_vol_20d"] is None:
                    reasons.append("missing_market_index_context")
            elif norm_variant == "B_EXISTING_CONSOLIDATED_BENCHMARK":
                if window in ("close", "pre_listing") and feats.get("sub_total") is None and h.market == "IN_MAIN":
                    reasons.append("missing_historical_consolidated_sub")
            elif norm_variant in ("C_NSE_NATIVE", "D_BSE_NATIVE", "E_VERIFIED_CONSOLIDATED_EXCHANGE", "F_SUBSCRIPTION_TRAJECTORY"):
                if not has_verified_obs:
                    reasons.append("no_verified_exchange_observations")
                if norm_variant == "E_VERIFIED_CONSOLIDATED_EXCHANGE":
                    reasons.append("consolidated_denominator_unverified")
            elif norm_variant == "G_FUNDAMENTAL_MARKET_CONTEXT":
                if not has_verified_filing:
                    reasons.append("no_verified_financial_filing")

            elig = EligibilityDecision(
                canonical_ipo_id=canon_id,
                variant=norm_variant,
                window=window,
                eligible=len(reasons) == 0,
                abstention_reasons=tuple(dict.fromkeys(reasons)),
                evidence_class=h.evidence_class,
                cutoff_utc=cutoff_spec.cutoff_utc,
            )

            is_archival_unverified = h.evidence_class in (
                "historical_timestamp_unknown",
                "historical_final_only",
                "legacy_unknown",
            )
            hist_avail_status = (
                "unknown_historical_availability"
                if (is_archival_unverified and not has_verified_filing and not has_verified_obs)
                else "verified_pre_cutoff"
            )

            prov_dict: dict[str, FeatureProvenance] = {}
            for fn in allowed_feats:
                if fn in sub_provenance:
                    prov_dict[fn] = sub_provenance[fn]
                elif fn in filing_provenance:
                    prov_dict[fn] = filing_provenance[fn]
                elif fn.startswith(("idx_", "vix")):
                    prov_dict[fn] = FeatureProvenance(
                        feature_name=fn,
                        value=feats.get(fn),
                        provider="market_indices",
                        exchange_scope=h.selected_exchange or (h.exchange or "unknown"),
                        calculation_version=CODE_VERSION,
                        cutoff_utc=cutoff_spec.cutoff_utc,
                        first_available_utc=context_avail_utc,
                        formula=fn,
                        missing_reason=None if feats.get(fn) is not None else "missing_in_index_history",
                        eligible=elig.eligible,
                    )
                else:
                    src_avail = None if is_archival_unverified else h.first_available_utc
                    formula_desc = (
                        f"{fn} [local_materialization_utc={h.first_available_utc}; source_availability=unknown]"
                        if is_archival_unverified
                        else fn
                    )
                    prov_dict[fn] = FeatureProvenance(
                        feature_name=fn,
                        value=feats.get(fn),
                        provider=h.source,
                        exchange_scope=h.selected_exchange or (h.exchange or "unknown"),
                        calculation_version=CODE_VERSION,
                        cutoff_utc=cutoff_spec.cutoff_utc,
                        first_available_utc=src_avail,
                        formula=formula_desc,
                        missing_reason=(
                            "unknown_historical_availability"
                            if (feats.get(fn) is None and is_archival_unverified)
                            else (None if feats.get(fn) is not None else "missing_in_source")
                        ),
                        eligible=elig.eligible,
                    )

            examples.append(
                TrainingExample(
                    canonical_ipo_id=canon_id,
                    variant=norm_variant,
                    window=window,
                    cutoff=cutoff_spec,
                    identity=ident,
                    raw_evidence={
                        "source": h.source,
                        "source_dataset": h.source_dataset,
                        "exchange": h.exchange,
                        "local_materialization_utc": h.first_available_utc,
                    },
                    normalized_evidence={
                        "selected_exchange": h.selected_exchange,
                        "open_date": h.open_date,
                        "close_date": h.close_date,
                        "listing_date": h.listing_date,
                        "context_as_of": context_as_of_iso,
                    },
                    features=feats,
                    feature_provenance=prov_dict,
                    outcome=lbl,
                    eligibility=elig,
                    diagnostics={
                        "evidence_class": h.evidence_class,
                        "historical_availability_status": hist_avail_status,
                        "local_materialization_utc": h.first_available_utc,
                        "context_as_of": context_as_of_iso,
                        "eligible": elig.eligible,
                        "abstention_reasons": list(elig.abstention_reasons),
                    },
                )
            )
        timings["features_s"] = round(time.perf_counter() - t0, 4)
        _log_progress(f"stage=features examples={len(examples)} ({timings['features_s']}s)", enabled=progress)

        # Quality & leakage audits: preserve full provenance without mutating or clearing first_available_utc
        t0 = time.perf_counter()
        all_quarantines = base_quarantines + id_quarantines + synthetic_quarantines
        quality_res, extra_quarantines = audit_quality_with_quarantines(
            examples,
            quarantined=all_quarantines,
            identities=identities,
            outcomes=all_labels,
            allow_archival_baseline=(norm_variant in ("A_STRUCTURAL_BASELINE", "B_EXISTING_CONSOLIDATED_BENCHMARK")),
        )
        all_quarantines.extend(extra_quarantines)

        eligible_examples = [ex for ex in examples if ex.eligibility.eligible]
        leakage_res = audit_leakage(
            eligible_examples,
            allowed_features=allowed_feats,
            strict=True,
            require_verified_timestamps=(norm_variant not in ("A_STRUCTURAL_BASELINE", "B_EXISTING_CONSOLIDATED_BENCHMARK")),
        )
        timings["audit_s"] = round(time.perf_counter() - t0, 4)
        _log_progress(f"stage=audit eligible={len(eligible_examples)} leakage_passed={leakage_res.passed} ({timings['audit_s']}s)", enabled=progress)

        t0 = time.perf_counter()
        cov_map = evaluate_all_variants(
            reconstructed=rec_out,
            identities=identities,
            observations=obs_clean,
            filings=filings_clean,
            config_dir=cfg_dir,
            audited_parquet=audited_parquet,
            indices=indices_df,
            holidays=cal.holidays,
            prepared_indices=prepared_idx_cache,
        )
        split_recs = extract_variant_split_records(
            norm_variant,
            reconstructed=rec_out,
            identities=identities,
            observations=obs_clean,
            filings=filings_clean,
            config_dir=cfg_dir,
            audited_parquet=audited_parquet,
            indices=indices_df,
            holidays=cal.holidays,
            prepared_indices=prepared_idx_cache,
        )
        splits = build_chronological_splits(split_recs, min_train_events=30, step_by="year", holidays=cal.holidays)
        folds_by_var = {norm_variant: splits}
        readiness_map = assess_all_variants(
            cov_map,
            quality_results={norm_variant: quality_res},
            leakage_results={norm_variant: leakage_res},
            chronological_folds_by_variant=folds_by_var,
        )
        variant_cov = cov_map[norm_variant]
        variant_readiness = readiness_map[norm_variant]
        timings["readiness_s"] = round(time.perf_counter() - t0, 4)
        _log_progress(f"stage=readiness state={variant_readiness.readiness_state} splits={len(splits)} ({timings['readiness_s']}s)", enabled=progress)

        # Separated tabular layers sorted deterministically
        dataset_rows = []
        feature_rows = []
        label_rows = []
        eligibility_rows = []
        for ex in sorted(examples, key=lambda e: (e.outcome.outcome_available_utc or "", e.cutoff.cutoff_utc or "", e.canonical_ipo_id, e.window)):
            row_id = {"canonical_ipo_id": ex.canonical_ipo_id, "window": ex.window, "cutoff_utc": ex.cutoff.cutoff_utc}
            feature_rows.append({**row_id, **ex.features})
            label_rows.append({**ex.outcome.to_dict(), "source_ipo_id": ex.outcome.canonical_ipo_id, **row_id})
            eligibility_rows.append({**ex.eligibility.to_dict(), "market": ex.identity.market})
            dataset_rows.append({
                **row_id,
                "market": ex.identity.market,
                "exchange": ex.identity.exchanges[0] if ex.identity.exchanges else None,
                "eligible": ex.eligibility.eligible,
                "evidence_class": ex.diagnostics.get("evidence_class"),
                **ex.features,
                "list_open_gain_pct": ex.outcome.list_open_gain_pct,
                "open_label_status": ex.outcome.open_label_status,
            })

        dataset_df = pd.DataFrame(dataset_rows) if dataset_rows else pd.DataFrame({"canonical_ipo_id": pd.Series(dtype="string")})
        features_df = pd.DataFrame(feature_rows) if feature_rows else pd.DataFrame(columns=["canonical_ipo_id", "window", "cutoff_utc", *allowed_feats])
        labels_df = pd.DataFrame(label_rows) if label_rows else pd.DataFrame(columns=["canonical_ipo_id", "window", "cutoff_utc"])
        eligibility_df = pd.DataFrame(eligibility_rows) if eligibility_rows else pd.DataFrame(columns=["canonical_ipo_id", "variant", "window", "eligible"])
        quarantine_df = pd.DataFrame([q.to_dict() for q in sorted(all_quarantines, key=lambda q: (q.record_id, q.canonical_ipo_id))]) if all_quarantines else pd.DataFrame(columns=["record_id", "canonical_ipo_id", "scope", "reason_code", "detail", "source", "quarantined_at_utc"])

        feature_registry_payload = {
            "schema_version": SCHEMA_VERSION,
            "dataset_version": DATASET_VERSION,
            "variant": norm_variant,
            "window": window,
            "feature_order": list(allowed_feats),
            "feature_count": len(allowed_feats),
        }
        provenance_payload = {
            "schema_version": SCHEMA_VERSION,
            "dataset_version": DATASET_VERSION,
            "variant": norm_variant,
            "source_fingerprints": rec_out.get("source_fingerprints", {}),
            "identity_summary": id_summary,
            "synthetic_excluded_count": len(synthetic_quarantines),
        }
        split_payload = {"variant": norm_variant, "fold_count": len(splits), "folds": splits}
        coverage_payload = {v: r.to_dict() for v, r in cov_map.items()}
        readiness_payload = {v: r.to_dict() for v, r in readiness_map.items()}

        # Deterministic content hash EXCLUDING runtime timestamps
        content_hash = deterministic_content_hash({
            "schema_version": SCHEMA_VERSION,
            "dataset_version": DATASET_VERSION,
            "variant": norm_variant,
            "window": window,
            "markets": list(markets_allowed),
            "features_digest": compute_table_content_digest(features_df),
            "labels_digest": compute_table_content_digest(labels_df),
            "eligibility_digest": compute_table_content_digest(eligibility_df),
            "quarantine_digest": compute_table_content_digest(quarantine_df),
            "feature_registry": feature_registry_payload,
            "splits": split_payload,
            "coverage": coverage_payload[norm_variant],
        })

        config_fp = deterministic_content_hash({
            "variant": norm_variant,
            "markets": list(markets_allowed),
            "window": window,
            "holidays": sorted(str(d) for d in cal.holidays),
            "as_of_utc": as_of_dt.isoformat() if as_of_dt else None,
        })
        ev_counts: dict[str, int] = {}
        for ex in examples:
            ec = str(ex.diagnostics.get("evidence_class") or "unknown")
            ev_counts[ec] = ev_counts.get(ec, 0) + 1

        run_dir: Path | None = None
        verification_res: dict[str, Any] | None = None
        output_bytes = 0

        if write:
            t0 = time.perf_counter()
            base_out = Path(output_dir) if output_dir is not None else default_task09a_root(cfg_dir) / "runs"
            validate_output_destination(base_out, config_dir=cfg_dir)
            base_out.mkdir(parents=True, exist_ok=True, mode=0o700)
            target_run = base_out / f"{DATASET_VERSION}-{norm_variant.lower()}-{content_hash[:12]}"
            validate_output_destination(target_run, config_dir=cfg_dir)

            staging = base_out / f".staging-{uuid.uuid4().hex[:12]}"
            staging.mkdir(parents=True, exist_ok=True, mode=0o700)
            checksums: dict[str, str] = {}
            try:
                for fname, frame in (
                    ("dataset.parquet", dataset_df),
                    ("features.parquet", features_df),
                    ("labels.parquet", labels_df),
                    ("eligibility.parquet", eligibility_df),
                    ("quarantine.parquet", quarantine_df),
                ):
                    fp = staging / fname
                    frame.to_parquet(fp, index=False)
                    try:
                        os.chmod(fp, 0o600)
                    except OSError:
                        pass
                    checksums[fname] = sha256_file(fp)

                for fname, payload in (
                    ("feature_registry.json", feature_registry_payload),
                    ("provenance.json", provenance_payload),
                    ("split_manifest.json", split_payload),
                    ("coverage.json", coverage_payload),
                    ("quality_report.json", quality_res.to_dict()),
                    ("leakage_report.json", leakage_res.to_dict()),
                    ("training_readiness.json", readiness_payload),
                ):
                    checksums[fname] = write_private_json(staging / fname, payload)

                built_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
                manifest_obj = build_dataset_manifest(
                    dataset_variant=norm_variant,
                    config_fingerprint=config_fp,
                    content_hash=content_hash,
                    built_at_utc=built_at,
                    data_availability_cutoff_utc=as_of_dt.isoformat() if as_of_dt else None,
                    source_fingerprints=rec_out.get("source_fingerprints", {}),
                    input_row_counts={
                        "historical_india_rows": len(filtered_hist),
                        "observations": len(obs_clean),
                        "filings": len(filings_clean),
                    },
                    output_row_counts={
                        "dataset_rows": len(dataset_df),
                        "eligible_unique_ipos": len(eligible_examples),
                        "quarantine_rows": len(quarantine_df),
                    },
                    feature_order=allowed_feats,
                    evidence_class_counts=ev_counts,
                    artifact_checksums=checksums,
                    training_readiness_by_variant={v: r.readiness_state for v, r in readiness_map.items()},
                    protected_artifacts_modified=(protected_artifact_hashes(config_dir=cfg_dir) != protected_before),
                )
                write_private_json(staging / "dataset_manifest.json", manifest_obj.to_dict())

                backup_run: Path | None = None
                try:
                    if target_run.exists():
                        backup_run = base_out / f".backup-{uuid.uuid4().hex[:12]}"
                        os.replace(target_run, backup_run)
                    os.replace(staging, target_run)
                    run_dir = target_run
                    if backup_run is not None and backup_run.exists():
                        shutil.rmtree(backup_run, ignore_errors=True)
                except Exception:
                    if backup_run is not None and backup_run.exists() and not target_run.exists():
                        os.replace(backup_run, target_run)
                    raise
            finally:
                if staging.exists():
                    shutil.rmtree(staging, ignore_errors=True)
            timings["materialization_s"] = round(time.perf_counter() - t0, 4)

            t0 = time.perf_counter()
            verification_res = verify_run_artifacts(run_dir)
            timings["verification_s"] = round(time.perf_counter() - t0, 4)
            output_bytes = sum(p.stat().st_size for p in run_dir.iterdir() if p.is_file())
            if not verification_res["verified"]:
                raise RuntimeError(f"Post-write artifact verification failed: {verification_res['issues']}")

        protected_after = protected_artifact_hashes(config_dir=cfg_dir)
        protected_modified = protected_after != protected_before
        _, peak_mem = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    timings["total_s"] = round(time.perf_counter() - t_start, 4)

    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_version": DATASET_VERSION,
        "dataset_variant": norm_variant,
        "window": window,
        "status": "materialized" if (write and verification_res and verification_res["verified"]) else "evaluated_offline",
        "content_hash": content_hash,
        "run_dir": str(run_dir) if run_dir is not None else None,
        "source_counts": {
            "inventory_processed_parquets": len(inv.get("processed", [])),
            "historical_india_rows": len(filtered_hist),
            "unique_identities": len(identities),
            "observations": len(obs_clean),
            "filings": len(filings_clean),
        },
        "eligible_unique_ipos": int(variant_cov.eligible_unique_ipos),
        "rejected_unique_ipos": int(max(0, variant_cov.total_unique_ipos - variant_cov.eligible_unique_ipos)),
        "quarantine_counts": quality_res.quarantine_counts,
        "label_counts": variant_cov.outcome_counts,
        "feature_counts": {
            "allowed_feature_count": len(allowed_feats),
            "completeness": variant_cov.feature_completeness,
        },
        "leakage_status": "PASS" if leakage_res.passed else "FAIL",
        "training_readiness": variant_readiness.readiness_state,
        "training_readiness_all_variants": {v: r.readiness_state for v, r in readiness_map.items()},
        "blocker_reason_codes": list(variant_readiness.blocker_reason_codes),
        "network_calls": 0,
        "mutated": bool(write),
        "protected_artifacts_modified": protected_modified,
        "protected_artifact_hashes": protected_after,
        "promotion_decision": "none",
        "quality_report": quality_res.to_dict(),
        "leakage_report": leakage_res.to_dict(),
        "coverage_report": {v: r.to_dict() for v, r in cov_map.items()},
        "readiness_report": {v: r.to_dict() for v, r in readiness_map.items()},
        "splits_count": len(splits),
        "verification": verification_res,
        "performance": {
            "timings_seconds": timings,
            "peak_memory_mb": round(peak_mem / (1024.0 * 1024.0), 2),
            "output_bytes": int(output_bytes),
        },
    }
