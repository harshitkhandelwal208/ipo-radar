"""Task 09A.6 dataset-variant coverage evaluation and strict chronological split planner.

Evaluates all 7 candidate dataset variants (`DATASET_VARIANTS`) strictly on unique
India IPO listing events (`canonical_ipo_id`), never counting repeated snapshot rows,
synthetic fixtures, retired GMP columns, or backdated post-hoc archives as
exchange-native point-in-time evidence.
"""
from __future__ import annotations

import json
import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ipo_radar import config
from ipo_radar.data.context import PreparedIndexContext, point_in_time_context, prepare_point_in_time_index_cache
from ipo_radar.data.exchange_native.contracts import (
    DATASET_VARIANTS,
    IST,
    UTC,
    VALID_MARKETS,
    CanonicalIPOIdentity,
    CoverageReport,
    FilingEvidenceRecord,
    HistoricalIssueRecord,
    OutcomeLabel,
    PredictionCutoffSpec,
    QuarantineRecord,
    SourceObservationRecord,
    ensure_aware_utc,
)
from ipo_radar.data.exchange_native.fundamentals import (
    coerce_filing_record,
    normalize_financial_block,
    select_point_in_time_filing,
)
from ipo_radar.data.exchange_native.identity import reconcile_identities
from ipo_radar.data.exchange_native.inventory import FUNDAMENTAL_COLS, INDIA_MARKETS, open_sqlite_readonly
from ipo_radar.data.exchange_native.reconstruct import (
    _reconstruct_sqlite_supplemental,
    reconstruct_historical_evidence,
)
from ipo_radar.data.exchange_native.subscriptions import (
    PREDICTION_WINDOWS,
    coerce_observation_record,
    consolidate_exchange_observations,
    normalize_category,
    resolve_prediction_windows,
    select_asof_observations,
)
from ipo_radar.data.label_audit import (
    STATUS_VALID_NONZERO,
    STATUS_VERIFIED_FLAT,
    select_primary_exchange,
)
from ipo_radar.live import filing_import, observation_store
from ipo_radar.model.cutoffs import coerce_date, listing_outcome_available_utc

SUBSCRIPTION_WINDOWS: tuple[str, ...] = (
    "opening_day",
    "day1",
    "day2",
    "closing_intraday",
    "close",
    "pre_listing",
)

_NON_ELIGIBLE_IDENTITY_STATES: frozenset[str] = frozenset({
    "conflicting",
    "quarantined",
    "ambiguous",
})

_VERIFIED_OBS_CLASSES: frozenset[str] = frozenset({
    "verified_exchange_timestamped",
    "verified_consolidated_timestamped",
})


def _finite_pos(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f > 0.0 else None


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _is_synthetic_obs(obs: SourceObservationRecord) -> bool:
    return (
        obs.evidence_class == "synthetic_fixture"
        or obs.acquisition_mode == "synthetic_fixture"
        or bool(obs.provenance.get("is_synthetic"))
    )


def _is_synthetic_filing(filing: FilingEvidenceRecord) -> bool:
    return (
        filing.evidence_class == "synthetic_fixture"
        or filing.transcription_mode == "synthetic_fixture"
    )


def _is_genuine_exchange_obs(obs: SourceObservationRecord, *, expected_provider: str | None = None) -> bool:
    """Return True only when an observation is genuinely timestamped exchange/consolidated evidence."""
    if _is_synthetic_obs(obs):
        return False
    if obs.acquisition_mode in ("injected_provider", "unknown"):
        return False
    if obs.evidence_class in (
        "quarantined",
        "legacy_unknown",
        "historical_final_only",
        "historical_timestamp_unknown",
    ):
        return False
    if expected_provider is not None and obs.provider.strip().lower() != expected_provider:
        return False
    if obs.evidence_class not in _VERIFIED_OBS_CLASSES:
        if obs.evidence_class == "local_operator_import" and obs.provenance.get("independently_verified") is True:
            pass
        else:
            return False
    if obs.source_time_utc is None or obs.available_at_utc is None:
        return False
    try:
        src_dt = ensure_aware_utc(obs.source_time_utc, name="source_time_utc")
        avail_dt = ensure_aware_utc(obs.available_at_utc, name="available_at_utc")
    except (TypeError, ValueError):
        return False
    if src_dt is None or avail_dt is None or src_dt > avail_dt:
        return False
    return obs.value is not None or obs.quantity_bid is not None


def _has_clean_open_outcome(outcome: OutcomeLabel | None) -> bool:
    return (
        outcome is not None
        and outcome.list_open_gain_pct is not None
        and math.isfinite(outcome.list_open_gain_pct)
        and not outcome.is_quarantined
        and not outcome.is_disputed
        and outcome.open_label_status in (STATUS_VALID_NONZERO, STATUS_VERIFIED_FLAT)
    )


def _load_filings_from_sqlite(config_dir: Path) -> list[FilingEvidenceRecord]:
    db_path = config_dir / filing_import.DB_NAME
    if not db_path.is_file():
        return []
    conn = open_sqlite_readonly(db_path)
    if conn is None:
        return []
    filings: list[FilingEvidenceRecord] = []
    with closing(conn):
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='filings'"
        ).fetchone()
        if not has_tbl:
            return []
        rows = conn.execute("SELECT record_json FROM filings ORDER BY ipo_id, revision").fetchall()
        for (rec_json,) in rows:
            payload = json.loads(rec_json)
            filings.append(coerce_filing_record(payload))
    return filings


def _load_observations_from_sqlite(config_dir: Path) -> list[SourceObservationRecord]:
    records: list[SourceObservationRecord] = []
    obs_db = config_dir / "observation_store.sqlite"
    if obs_db.is_file():
        for raw in observation_store.history(db_path=obs_db):
            records.append(coerce_observation_record(raw))
    return records


def _obs_from_supplemental(rec: HistoricalIssueRecord) -> SourceObservationRecord | None:
    rf = rec.raw_fields or {}
    if "category" not in rf and "value" not in rf:
        return None
    prov = dict(rf)
    src_time = rf.get("source_time_utc") or (
        rec.first_available_utc if rec.evidence_class in _VERIFIED_OBS_CLASSES else None
    )
    return SourceObservationRecord(
        observation_id=f"supp:{rec.source_dataset}:{rec.canonical_ipo_id}:{rf.get('category')}:{rec.first_available_utc}",
        canonical_ipo_id=rec.canonical_ipo_id,
        provider=rec.source,
        exchange=rec.selected_exchange or rec.exchange or "",
        semantic_scope=str(rf.get("semantic_scope") or ""),
        acquisition_mode=str(rf.get("acquisition_mode") or "legacy"),
        category=str(rf.get("category") or "total"),
        value=_finite_float(rf.get("value")),
        source_time_utc=src_time,
        available_at_utc=rec.first_available_utc,
        event_kind=str(rf.get("event_kind") or "observation"),
        evidence_class=rec.evidence_class,
        segment=rec.market,
        provenance=prov,
    )


@dataclass
class _IPOEventBundle:
    canonical_ipo_id: str
    market: str
    exchanges: tuple[str, ...]
    open_date: str | None
    close_date: str | None
    listing_date: str | None
    identity: CanonicalIPOIdentity | None
    historical_records: list[HistoricalIssueRecord] = field(default_factory=list)
    outcome: OutcomeLabel | None = None
    observations: list[SourceObservationRecord] = field(default_factory=list)
    filings: list[FilingEvidenceRecord] = field(default_factory=list)
    quarantined: bool = False
    identity_untrusted: bool = False


@dataclass
class _PreparedCoverageContext:
    events: dict[str, _IPOEventBundle]
    indices: pd.DataFrame | None
    holidays: frozenset[date]
    pit_context_cache: dict[tuple[str, str | None, str], dict[str, Any]]
    window_cache: dict[str, dict[str, PredictionCutoffSpec]]
    synthetic_excluded_count: int
    non_india_excluded_count: int
    raw_quarantine_count: int
    prepared_indices: PreparedIndexContext | None = None


def _resolve_indices(
    indices: pd.DataFrame | None,
    audited_parquet: Path | str | None,
    default_workspace_mode: bool,
) -> pd.DataFrame | None:
    if indices is not None:
        return indices
    if audited_parquet is not None:
        sibling = Path(audited_parquet).parent / "indices.parquet"
        if sibling.is_file():
            return pd.read_parquet(sibling)
    if (default_workspace_mode or audited_parquet is None) and config.INDICES_PARQUET.is_file():
        return pd.read_parquet(config.INDICES_PARQUET)
    return None


def _coerce_historical_record(item: Any) -> HistoricalIssueRecord:
    if isinstance(item, HistoricalIssueRecord):
        return item
    if isinstance(item, Mapping):
        cid = str(item.get("canonical_ipo_id") or item.get("ipo_id") or "")
        raw_fields = dict(item.get("raw_fields") or {})
        for k in (
            "company",
            "symbol",
            "sector",
            "issue_price",
            "price_low",
            "price_high",
            "lot_size",
            "issue_size_m",
            "fresh_issue_pct",
            "ofs_pct",
            "sub_qib",
            "sub_nii",
            "sub_retail",
            "sub_total",
            "sub_total_d1",
            "sub_total_d2",
            "sub_total_d3",
            *FUNDAMENTAL_COLS,
        ):
            if k in item and k not in raw_fields and item[k] is not None:
                raw_fields[k] = item[k]
        sel_ex = item.get("selected_exchange")
        if sel_ex is None and item.get("exchange"):
            sel_ex_str, _ = select_primary_exchange(item.get("exchange"))
            sel_ex = sel_ex_str or None
        return HistoricalIssueRecord(
            canonical_ipo_id=cid,
            source=str(item.get("source") or "unknown"),
            source_dataset=str(item.get("source_dataset") or "mapping"),
            market=str(item.get("market") or "IN_MAIN"),
            exchange=item.get("exchange"),
            selected_exchange=sel_ex,
            open_date=item.get("open_date"),
            close_date=item.get("close_date"),
            listing_date=item.get("listing_date"),
            evidence_class=str(item.get("evidence_class") or "historical_timestamp_unknown"),
            first_available_utc=item.get("first_available_utc"),
            file_sha256=item.get("file_sha256"),
            raw_fields=raw_fields,
        )
    raise TypeError(f"Expected HistoricalIssueRecord or Mapping, got {type(item).__name__}")


def _coerce_outcome_label(item: Any) -> OutcomeLabel:
    if isinstance(item, OutcomeLabel):
        return item
    if isinstance(item, Mapping):
        cid = str(item.get("canonical_ipo_id") or item.get("ipo_id") or "")
        return OutcomeLabel(
            canonical_ipo_id=cid,
            list_open_gain_pct=_finite_float(item.get("list_open_gain_pct")),
            list_close_gain_pct=_finite_float(item.get("list_close_gain_pct")),
            list_high_gain_pct=_finite_float(item.get("list_high_gain_pct")),
            list_low_gain_pct=_finite_float(item.get("list_low_gain_pct")),
            open_label_status=str(item.get("open_label_status") or "missing_price"),
            open_label_reason=str(item.get("open_label_reason") or ""),
            selected_exchange=item.get("selected_exchange"),
            is_disputed=bool(item.get("is_disputed", False)),
            is_quarantined=bool(item.get("is_quarantined", False)),
            outcome_available_utc=item.get("outcome_available_utc"),
            label_source=str(item.get("label_source") or "mapping"),
        )
    raise TypeError(f"Expected OutcomeLabel or Mapping, got {type(item).__name__}")


def _extract_identity_list(identities: Any) -> list[CanonicalIPOIdentity]:
    if identities is None:
        return []
    if isinstance(identities, tuple) and len(identities) == 3 and isinstance(identities[0], Sequence):
        raw_list = identities[0]
    elif isinstance(identities, Mapping) and "identities" in identities:
        raw_list = identities["identities"]
    else:
        raw_list = identities
    out: list[CanonicalIPOIdentity] = []
    for item in raw_list:
        if isinstance(item, CanonicalIPOIdentity):
            out.append(item)
        elif isinstance(item, Mapping):
            out.append(CanonicalIPOIdentity(**item))
        else:
            raise TypeError(f"Unsupported identity item type {type(item).__name__}")
    return out


def _prepare_coverage_context(
    *,
    reconstructed: Mapping[str, Any] | Sequence[Any] | None = None,
    identities: Any = None,
    observations: Iterable[SourceObservationRecord | Mapping[str, Any]] | None = None,
    filings: Iterable[FilingEvidenceRecord | Mapping[str, Any]] | None = None,
    config_dir: Path | str | None = None,
    audited_parquet: Path | str | None = None,
    indices: pd.DataFrame | None = None,
    holidays: Collection[date | str] = (),
    prepared_indices: PreparedIndexContext | None = None,
) -> _PreparedCoverageContext:
    default_workspace_mode = (
        reconstructed is None
        and identities is None
        and observations is None
        and filings is None
        and config_dir is None
        and audited_parquet is None
    )

    cfg_path: Path | None = Path(config_dir) if config_dir is not None else (config.CONFIG_DIR if default_workspace_mode else None)

    hist_records: list[HistoricalIssueRecord] = []
    outcome_list: list[OutcomeLabel] = []
    quarantine_list: list[QuarantineRecord] = []
    supp_records: list[HistoricalIssueRecord] = []

    if reconstructed is not None:
        if isinstance(reconstructed, Mapping):
            hist_records = [_coerce_historical_record(r) for r in reconstructed.get("historical_records", ())]
            outcome_list = [_coerce_outcome_label(o) for o in reconstructed.get("outcome_labels", ())]
            quarantine_list = list(reconstructed.get("quarantine_records", ()))
            supp_records = [_coerce_historical_record(r) for r in reconstructed.get("supplemental_evidence_records", ())]
        else:
            for item in reconstructed:
                rec = _coerce_historical_record(item)
                hist_records.append(rec)
                if isinstance(item, Mapping) and (
                    "list_open_gain_pct" in item or "open_label_status" in item or "is_quarantined" in item
                ):
                    outcome_list.append(_coerce_outcome_label(item))
    elif audited_parquet is not None:
        rec_out = reconstruct_historical_evidence(
            audited_parquet=Path(audited_parquet),
            config_dir=cfg_path,
        )
        hist_records = list(rec_out["historical_records"])
        outcome_list = list(rec_out["outcome_labels"])
        quarantine_list = list(rec_out["quarantine_records"])
        supp_records = list(rec_out["supplemental_evidence_records"])
    elif default_workspace_mode and config.IPOS_PARQUET.is_file():
        rec_out = reconstruct_historical_evidence(
            audited_parquet=config.IPOS_PARQUET,
            config_dir=cfg_path,
        )
        hist_records = list(rec_out["historical_records"])
        outcome_list = list(rec_out["outcome_labels"])
        quarantine_list = list(rec_out["quarantine_records"])
        supp_records = list(rec_out["supplemental_evidence_records"])
    elif cfg_path is not None:
        supp_records, _ = _reconstruct_sqlite_supplemental(cfg_path, None)

    # Coerce observations & filings (excluding synthetic fixtures with audit counter)
    obs_list: list[SourceObservationRecord] = []
    if observations is not None:
        obs_list = [coerce_observation_record(o) for o in observations]
    elif cfg_path is not None:
        obs_list = _load_observations_from_sqlite(cfg_path)
    for srec in supp_records:
        if srec.source_dataset in ("state.sqlite", "observation_store.sqlite"):
            obs = _obs_from_supplemental(srec)
            if obs is not None and not (
                srec.source_dataset == "observation_store.sqlite" and observations is None and cfg_path is not None
            ):
                obs_list.append(obs)

    filing_list: list[FilingEvidenceRecord] = []
    if filings is not None:
        filing_list = [coerce_filing_record(f) for f in filings]
    elif cfg_path is not None:
        filing_list = _load_filings_from_sqlite(cfg_path)

    # Separate synthetic fixtures and non-India rows upfront
    synthetic_excluded = 0
    non_india_excluded = 0

    clean_hist: list[HistoricalIssueRecord] = []
    for r in hist_records:
        if r.evidence_class == "synthetic_fixture":
            synthetic_excluded += 1
            continue
        if r.market not in INDIA_MARKETS:
            non_india_excluded += 1
            continue
        clean_hist.append(r)

    clean_obs: list[SourceObservationRecord] = []
    for o in obs_list:
        if _is_synthetic_obs(o):
            synthetic_excluded += 1
            continue
        if o.segment and o.segment not in INDIA_MARKETS:
            non_india_excluded += 1
            continue
        clean_obs.append(o)

    clean_filings: list[FilingEvidenceRecord] = []
    for f in filing_list:
        if _is_synthetic_filing(f):
            synthetic_excluded += 1
            continue
        clean_filings.append(f)

    # Reconcile or load identities
    ident_list = _extract_identity_list(identities)
    ident_quarantines: list[QuarantineRecord] = []
    if identities is None and clean_hist:
        hist_dicts = [
            {
                "record_id": r.canonical_ipo_id,
                "source": "audited_parquet" if r.source_dataset.endswith(".parquet") else r.source,
                "company": r.raw_fields.get("company"),
                "symbol": r.raw_fields.get("symbol"),
                "market": r.market,
                "exchange": r.exchange,
                "open_date": r.open_date,
                "close_date": r.close_date,
                "listing_date": r.listing_date,
                "is_quarantined": r.evidence_class == "quarantined",
            }
            for r in clean_hist
        ]
        ident_list, ident_quarantines, _ = reconcile_identities(hist_dicts)

    id_to_canonical: dict[str, str] = {}
    ident_by_cid: dict[str, CanonicalIPOIdentity] = {}
    for ident in ident_list:
        if ident.market not in (*INDIA_MARKETS, "CONFLICT"):
            non_india_excluded += 1
            continue
        ident_by_cid[ident.canonical_ipo_id] = ident
        id_to_canonical[ident.canonical_ipo_id] = ident.canonical_ipo_id
        for rid in ident.evidence.get("record_ids", ()):
            rid_s = str(rid)
            id_to_canonical[rid_s] = ident.canonical_ipo_id
            id_to_canonical[rid_s.strip()] = ident.canonical_ipo_id

    def _resolve_cid(raw_id: str) -> str:
        return id_to_canonical.get(raw_id) or id_to_canonical.get(raw_id.strip(), raw_id)

    events: dict[str, _IPOEventBundle] = {}

    def _get_or_create_event(
        raw_id: str,
        *,
        market: str = "IN_MAIN",
        exchanges: tuple[str, ...] = (),
        open_date: str | None = None,
        close_date: str | None = None,
        listing_date: str | None = None,
    ) -> _IPOEventBundle:
        cid = _resolve_cid(raw_id)
        ev = events.get(cid)
        if ev is None:
            ident = ident_by_cid.get(cid)
            ev = _IPOEventBundle(
                canonical_ipo_id=cid,
                market=ident.market if ident is not None else market,
                exchanges=ident.exchanges if ident is not None else exchanges,
                open_date=ident.open_date if ident is not None else open_date,
                close_date=ident.close_date if ident is not None else close_date,
                listing_date=ident.listing_date if ident is not None else listing_date,
                identity=ident,
                quarantined=(ident is not None and ident.resolution_state in ("conflicting", "quarantined")),
                identity_untrusted=(ident is not None and ident.resolution_state in _NON_ELIGIBLE_IDENTITY_STATES),
            )
            events[cid] = ev
        else:
            if ev.open_date is None and open_date is not None:
                ev.open_date = open_date
            if ev.close_date is None and close_date is not None:
                ev.close_date = close_date
            if ev.listing_date is None and listing_date is not None:
                ev.listing_date = listing_date
            if not ev.exchanges and exchanges:
                ev.exchanges = exchanges
        return ev

    for ident in ident_by_cid.values():
        _get_or_create_event(ident.canonical_ipo_id)

    for rec in clean_hist:
        ex_tuple: tuple[str, ...] = (rec.selected_exchange,) if rec.selected_exchange else ()
        ev = _get_or_create_event(
            rec.canonical_ipo_id,
            market=rec.market,
            exchanges=ex_tuple,
            open_date=rec.open_date,
            close_date=rec.close_date,
            listing_date=rec.listing_date,
        )
        ev.historical_records.append(rec)
        if rec.evidence_class == "quarantined":
            ev.quarantined = True

    for out in outcome_list:
        cid = _resolve_cid(out.canonical_ipo_id)
        ev = events.get(cid)
        if ev is None:
            continue
        if ev.outcome is None or (_has_clean_open_outcome(out) and not _has_clean_open_outcome(ev.outcome)):
            ev.outcome = out
        if out.is_quarantined or out.is_disputed:
            ev.quarantined = True

    for obs in clean_obs:
        ex_tuple = (obs.exchange.strip().upper(),) if obs.exchange and obs.exchange.strip().upper() in ("NSE", "BSE", "MCX-SX") else ()
        ev = _get_or_create_event(
            obs.canonical_ipo_id,
            market=obs.segment or "IN_MAIN",
            exchanges=ex_tuple,
        )
        ev.observations.append(obs)
        if obs.evidence_class == "quarantined":
            ev.quarantined = True

    for fl in clean_filings:
        terms = fl.terms or {}
        od = (terms.get("open_date") or {}).get("value") if isinstance(terms.get("open_date"), Mapping) else terms.get("open_date")
        cd = (terms.get("close_date") or {}).get("value") if isinstance(terms.get("close_date"), Mapping) else terms.get("close_date")
        ld = (terms.get("listing_date") or {}).get("value") if isinstance(terms.get("listing_date"), Mapping) else terms.get("listing_date")
        ev = _get_or_create_event(
            fl.canonical_ipo_id,
            open_date=str(od) if od else None,
            close_date=str(cd) if cd else None,
            listing_date=str(ld) if ld else None,
        )
        ev.filings.append(fl)

    # Deduplicate quarantine IDs across outcome and identity quarantines
    quarantined_cids = {_resolve_cid(q.canonical_ipo_id) for q in quarantine_list}
    quarantined_cids.update(_resolve_cid(q.canonical_ipo_id) for q in ident_quarantines)
    quarantined_cids.update(
        ev.canonical_ipo_id for ev in events.values() if ev.quarantined or ev.identity_untrusted
    )

    holiday_set = frozenset(d for h in holidays if (d := coerce_date(h)) is not None)
    idx_df = _resolve_indices(indices, audited_parquet, default_workspace_mode)
    hol_key = tuple(sorted(holiday_set))
    if prepared_indices is not None and prepared_indices.holidays_key == hol_key:
        prepared_idx: PreparedIndexContext | None = prepared_indices
    else:
        prepared_idx = prepare_point_in_time_index_cache(idx_df, holidays=holiday_set) if idx_df is not None else None

    return _PreparedCoverageContext(
        events=events,
        indices=idx_df,
        holidays=holiday_set,
        pit_context_cache={},
        window_cache={},
        synthetic_excluded_count=synthetic_excluded,
        non_india_excluded_count=non_india_excluded,
        raw_quarantine_count=len(quarantined_cids),
        prepared_indices=prepared_idx,
    )


def _get_windows(ctx: _PreparedCoverageContext, ev: _IPOEventBundle) -> dict[str, PredictionCutoffSpec]:
    cached = ctx.window_cache.get(ev.canonical_ipo_id)
    if cached is not None:
        return cached
    wins = resolve_prediction_windows(
        ev.open_date,
        ev.close_date,
        ev.listing_date,
        canonical_ipo_id=ev.canonical_ipo_id,
        holidays=ctx.holidays,
    )
    ctx.window_cache[ev.canonical_ipo_id] = wins
    return wins


def _get_pit_market_context(
    ctx: _PreparedCoverageContext,
    market: str,
    open_date: str | None,
    cutoff_utc_iso: str,
) -> dict[str, Any] | None:
    if ctx.indices is None or market not in VALID_MARKETS:
        return None
    key = (market, open_date, cutoff_utc_iso)
    cached = ctx.pit_context_cache.get(key)
    if cached is not None:
        return cached
    cpt = ensure_aware_utc(cutoff_utc_iso, name="cutoff_utc")
    assert cpt is not None
    res = point_in_time_context(
        market,
        indices=ctx.indices,
        cutoff_utc=cpt,
        open_date=open_date,
        holidays=ctx.holidays,
        prepared_cache=ctx.prepared_indices,
        include_filtered_df=False,
    )
    ctx.pit_context_cache[key] = res
    return res


def _best_historical_fields(ev: _IPOEventBundle) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for rec in ev.historical_records:
        for k, v in (rec.raw_fields or {}).items():
            if k not in merged and v is not None:
                merged[k] = v
    return merged


def _primary_date(ev: _IPOEventBundle) -> str | None:
    d = coerce_date(ev.listing_date) or coerce_date(ev.open_date) or coerce_date(ev.close_date)
    return d.isoformat() if d is not None else None


def _exchange_bucket(ev: _IPOEventBundle) -> str:
    if ev.exchanges:
        return ",".join(sorted(set(ev.exchanges)))
    for rec in ev.historical_records:
        if rec.selected_exchange:
            return rec.selected_exchange
    return "unknown"


def _evaluate_event_for_variant(
    variant: str,
    ev: _IPOEventBundle,
    ctx: _PreparedCoverageContext,
) -> tuple[bool, bool, bool, dict[str, bool], list[str], dict[str, Any]]:
    """Evaluate one unique IPO event for a single variant.

    Returns:
        (source_present, eligible, semantics_ok, feature_flags, supported_windows, extra_info)
    """
    clean_outcome = _has_clean_open_outcome(ev.outcome)
    if ev.market not in INDIA_MARKETS:
        return False, False, True, {}, [], {}
    if ev.quarantined or ev.identity_untrusted:
        return False, False, variant != "E_VERIFIED_CONSOLIDATED_EXCHANGE", {}, [], {}

    wins = _get_windows(ctx, ev)
    available_windows = [w for w in PREDICTION_WINDOWS if wins[w].available and wins[w].cutoff_utc]

    if variant == "B_EXISTING_CONSOLIDATED_BENCHMARK":
        if not ev.historical_records:
            return False, False, True, {}, [], {}
        rf = _best_historical_fields(ev)
        flags = {
            "issue_price": _finite_pos(rf.get("issue_price")) is not None,
            "issue_size_m": _finite_pos(rf.get("issue_size_m")) is not None,
            "lot_size": _finite_pos(rf.get("lot_size")) is not None,
            "open_date": ev.open_date is not None,
            "close_date": ev.close_date is not None,
            "sub_total": _finite_float(rf.get("sub_total")) is not None,
            "sub_qib": _finite_float(rf.get("sub_qib")) is not None,
            "sub_total_d1": _finite_float(rf.get("sub_total_d1")) is not None,
            "fresh_issue_pct": _finite_float(rf.get("fresh_issue_pct")) is not None,
        }
        return True, clean_outcome, True, flags, available_windows, {}

    if variant == "A_STRUCTURAL_BASELINE":
        rf = _best_historical_fields(ev)
        pre_open = wins["pre_open"]
        # Also allow pre-cutoff verified/imported filing terms if historical terms absent
        filing_terms: dict[str, Any] = {}
        if pre_open.available and pre_open.cutoff_utc and ev.filings:
            sel_f = select_point_in_time_filing(ev.filings, cutoff_utc=pre_open.cutoff_utc)
            if sel_f.selected is not None:
                filing_terms = dict(sel_f.selected.terms or {})

        def _term_pos(name: str) -> bool:
            if _finite_pos(rf.get(name)) is not None:
                return True
            raw = filing_terms.get(name)
            if isinstance(raw, Mapping):
                return _finite_pos(raw.get("value")) is not None
            return _finite_pos(raw) is not None

        def _term_pct(name: str) -> bool:
            v = _finite_float(rf.get(name))
            if v is not None and 0.0 <= v <= 100.0:
                return True
            raw = filing_terms.get(name)
            val = raw.get("value") if isinstance(raw, Mapping) else raw
            v2 = _finite_float(val)
            return v2 is not None and 0.0 <= v2 <= 100.0

        has_issue_size = _term_pos("issue_size_m")
        has_lot_size = _term_pos("lot_size")
        has_price_band = _term_pos("price_low") and _term_pos("price_high")
        has_price_ref = has_price_band or _term_pos("issue_price")
        has_fresh = _term_pct("fresh_issue_pct")
        has_schedule = pre_open.available and pre_open.cutoff_utc is not None and coerce_date(ev.listing_date) is not None

        if not (has_issue_size and has_lot_size and has_price_ref and has_schedule):
            return False, False, True, {}, [], {}

        mkt_ctx = _get_pit_market_context(ctx, ev.market, ev.open_date, pre_open.cutoff_utc)  # type: ignore[arg-type]
        has_idx_ret_5d = mkt_ctx is not None and math.isfinite(float(mkt_ctx.get("idx_ret_5d", float("nan"))))
        has_idx_ret_20d = mkt_ctx is not None and math.isfinite(float(mkt_ctx.get("idx_ret_20d", float("nan"))))
        has_idx_vol_20d = mkt_ctx is not None and math.isfinite(float(mkt_ctx.get("idx_vol_20d", float("nan"))))
        has_vix = mkt_ctx is not None and math.isfinite(float(mkt_ctx.get("vix_level", float("nan"))))
        context_valid = bool(mkt_ctx is not None and not mkt_ctx.get("stale", True) and has_idx_ret_20d)

        if not context_valid:
            return False, False, True, {}, [], {}

        flags = {
            "issue_size_m": has_issue_size,
            "lot_size": has_lot_size,
            "price_ref": has_price_ref,
            "price_band": has_price_band,
            "fresh_issue_pct": has_fresh,
            "idx_ret_5d": has_idx_ret_5d,
            "idx_ret_20d": has_idx_ret_20d,
            "idx_vol_20d": has_idx_vol_20d,
            "vix_level": has_vix,
        }
        return True, clean_outcome, True, flags, available_windows, {}

    if variant in ("C_NSE_NATIVE", "D_BSE_NATIVE"):
        target_provider = "nse" if variant == "C_NSE_NATIVE" else "bse"
        valid_obs = [o for o in ev.observations if _is_genuine_exchange_obs(o, expected_provider=target_provider)]
        if not valid_obs:
            return False, False, True, {}, [], {}
        supported_sub_wins: list[str] = []
        cats_seen: set[str] = set()
        for w in SUBSCRIPTION_WINDOWS:
            w_spec = wins[w]
            if not w_spec.available or not w_spec.cutoff_utc:
                continue
            sel = select_asof_observations(valid_obs, cutoff_utc=w_spec.cutoff_utc, canonical_ipo_id=ev.canonical_ipo_id)
            if sel.observations:
                supported_sub_wins.append(w)
                for o in sel.observations:
                    cats_seen.add(normalize_category(o.category))
        has_schedule = bool(supported_sub_wins) and coerce_date(ev.open_date) is not None
        if not has_schedule:
            return False, False, True, {}, [], {}
        flags = {
            "sub_total": "total" in cats_seen,
            "sub_qib": "qib" in cats_seen,
            "sub_nii": "nii" in cats_seen,
            "sub_retail": "retail" in cats_seen,
            "multi_window": len(supported_sub_wins) >= 2,
        }
        return True, clean_outcome, True, flags, supported_sub_wins, {}

    if variant == "E_VERIFIED_CONSOLIDATED_EXCHANGE":
        if ev.identity is None or ev.identity.resolution_state != "verified":
            return False, False, False, {}, [], {}
        cons_obs = [
            o
            for o in ev.observations
            if _is_genuine_exchange_obs(o)
            and o.evidence_class == "verified_consolidated_timestamped"
            and o.semantic_scope == "consolidated"
            and o.consolidation_scope not in ("", "unknown")
            and o.denominator_scope not in ("", "unknown")
            and o.anchor_scope not in ("", "unknown")
            and o.provenance.get("consolidation_verified") is not False
        ]
        nse_obs = [
            o for o in ev.observations if _is_genuine_exchange_obs(o, expected_provider="nse") and o.semantic_scope == "nse_single_exchange"
        ]
        bse_obs = [
            o for o in ev.observations if _is_genuine_exchange_obs(o, expected_provider="bse") and o.semantic_scope == "bse_exchange_only"
        ]

        consolidated_valid: list[SourceObservationRecord] = list(cons_obs)
        semantics_blocked = False
        if nse_obs and bse_obs:
            # Group by normalized category and verify consolidation per pair
            by_cat_nse: dict[str, list[SourceObservationRecord]] = {}
            by_cat_bse: dict[str, list[SourceObservationRecord]] = {}
            for o in nse_obs:
                by_cat_nse.setdefault(normalize_category(o.category), []).append(o)
            for o in bse_obs:
                by_cat_bse.setdefault(normalize_category(o.category), []).append(o)
            for cat in sorted(set(by_cat_nse) & set(by_cat_bse)):
                for no in by_cat_nse[cat]:
                    for bo in by_cat_bse[cat]:
                        non_overlap = bool(
                            no.provenance.get("non_overlapping_bid_pools")
                            and bo.provenance.get("non_overlapping_bid_pools")
                        )
                        cons_ver = bool(
                            no.provenance.get("consolidation_verified")
                            and bo.provenance.get("consolidation_verified")
                        )
                        denom_sem = (
                            no.denominator_scope
                            if no.denominator_scope == bo.denominator_scope and no.denominator_scope not in ("", "unknown")
                            else None
                        )
                        res = consolidate_exchange_observations(
                            no,
                            bo,
                            identity=ev.identity,
                            non_overlapping_bid_pools=non_overlap,
                            consolidation_verified=cons_ver,
                            denominator_semantics=denom_sem,
                        )
                        if res.eligible and res.consolidated is not None:
                            consolidated_valid.append(res.consolidated)
                        else:
                            semantics_blocked = True

        if not consolidated_valid:
            return False, False, not semantics_blocked and False, {}, [], {}

        supported_sub_wins = []
        cats_seen = set()
        for w in SUBSCRIPTION_WINDOWS:
            w_spec = wins[w]
            if not w_spec.available or not w_spec.cutoff_utc:
                continue
            sel = select_asof_observations(consolidated_valid, cutoff_utc=w_spec.cutoff_utc, canonical_ipo_id=ev.canonical_ipo_id)
            if sel.observations:
                supported_sub_wins.append(w)
                for o in sel.observations:
                    cats_seen.add(normalize_category(o.category))
        if not supported_sub_wins or coerce_date(ev.open_date) is None:
            return False, False, False, {}, [], {}
        flags = {
            "sub_total": "total" in cats_seen,
            "sub_qib": "qib" in cats_seen,
            "sub_nii": "nii" in cats_seen,
            "sub_retail": "retail" in cats_seen,
        }
        return True, clean_outcome, True, flags, supported_sub_wins, {}

    if variant == "F_SUBSCRIPTION_TRAJECTORY":
        valid_obs = [o for o in ev.observations if _is_genuine_exchange_obs(o)]
        if not valid_obs or coerce_date(ev.open_date) is None:
            return False, False, True, {}, [], {}
        supported_sub_wins = []
        distinct_ts: set[str] = set()
        cats_seen = set()
        for w in SUBSCRIPTION_WINDOWS:
            w_spec = wins[w]
            if not w_spec.available or not w_spec.cutoff_utc:
                continue
            sel = select_asof_observations(valid_obs, cutoff_utc=w_spec.cutoff_utc, canonical_ipo_id=ev.canonical_ipo_id)
            if sel.observations:
                supported_sub_wins.append(w)
                for o in sel.observations:
                    if o.source_time_utc:
                        distinct_ts.add(o.source_time_utc)
                    cats_seen.add(normalize_category(o.category))
        if len(supported_sub_wins) < 2 or len(distinct_ts) < 2:
            return False, False, True, {}, [], {}
        flags = {
            "multi_window_ge_2": len(supported_sub_wins) >= 2,
            "multi_window_ge_3": len(supported_sub_wins) >= 3,
            "sub_total": "total" in cats_seen,
            "sub_qib": "qib" in cats_seen,
        }
        return True, clean_outcome, True, flags, supported_sub_wins, {}

    if variant == "G_FUNDAMENTAL_MARKET_CONTEXT":
        pre_open = wins["pre_open"]
        if not pre_open.available or not pre_open.cutoff_utc or coerce_date(ev.listing_date) is None:
            return False, False, True, {}, [], {}
        if not ev.filings:
            return False, False, True, {}, [], {}
        sel_f = select_point_in_time_filing(
            ev.filings,
            cutoff_utc=pre_open.cutoff_utc,
        )
        if sel_f.selected is None:
            return False, False, True, {}, [], {}
        norm_fin = normalize_financial_block(sel_f.selected.financials, require_page_evidence=True)
        if not (norm_fin.present and norm_fin.valid and norm_fin.metrics):
            return False, False, True, {}, [], {}
        mkt_ctx = _get_pit_market_context(ctx, ev.market, ev.open_date, pre_open.cutoff_utc)
        if mkt_ctx is None or mkt_ctx.get("stale", True) or not math.isfinite(float(mkt_ctx.get("idx_ret_20d", float("nan")))):
            return False, False, True, {}, [], {}
        metrics = norm_fin.metrics

        def _metric_present(name: str) -> bool:
            raw_m = metrics.get(name)
            val = raw_m.get("value") if isinstance(raw_m, Mapping) else raw_m
            return _finite_float(val) is not None

        flags = {
            "revenue": _metric_present("revenue"),
            "pat": _metric_present("pat"),
            "total_debt": _metric_present("total_debt"),
            "net_worth": _metric_present("net_worth"),
            "eps_basic": _metric_present("eps_basic"),
            "idx_ret_20d": True,
            "vix_level": math.isfinite(float(mkt_ctx.get("vix_level", float("nan")))),
        }
        return True, clean_outcome, True, flags, available_windows, {}

    raise ValueError(f"Unsupported dataset variant: {variant!r}")


def _evaluate_variant_with_context(
    variant: str,
    ctx: _PreparedCoverageContext,
) -> CoverageReport:
    if variant not in DATASET_VARIANTS:
        raise ValueError(f"Unknown dataset variant {variant!r}; expected one of {DATASET_VARIANTS}")

    total_unique_ipos = len(ctx.events)
    eligible_unique_ipos = 0
    mainboard_eligible = 0
    sme_eligible = 0
    eligible_dates: list[str] = []
    coverage_by_year: dict[str, int] = {}
    coverage_by_window: dict[str, int] = {w: 0 for w in PREDICTION_WINDOWS}
    coverage_by_exchange: dict[str, int] = {}
    outcome_counts: dict[str, int] = {
        "positive": 0,
        "negative": 0,
        "verified_flat": 0,
        "missing": 0,
    }
    feature_hits: dict[str, int] = {}
    semantics_any = variant in (
        "A_STRUCTURAL_BASELINE",
        "B_EXISTING_CONSOLIDATED_BENCHMARK",
        "C_NSE_NATIVE",
        "D_BSE_NATIVE",
        "F_SUBSCRIPTION_TRAJECTORY",
        "G_FUNDAMENTAL_MARKET_CONTEXT",
    )
    semantics_established = False if variant == "E_VERIFIED_CONSOLIDATED_EXCHANGE" else semantics_any
    source_missing_label_count = 0

    for cid in sorted(ctx.events):
        ev = ctx.events[cid]
        src_present, is_elig, sem_ok, flags, supported_wins, _ = _evaluate_event_for_variant(variant, ev, ctx)
        if variant == "E_VERIFIED_CONSOLIDATED_EXCHANGE" and sem_ok and src_present:
            semantics_established = True
        if src_present and not is_elig and not _has_clean_open_outcome(ev.outcome) and not ev.quarantined:
            source_missing_label_count += 1
            outcome_counts["missing"] += 1
        if not is_elig:
            continue

        eligible_unique_ipos += 1
        if ev.market == "IN_MAIN":
            mainboard_eligible += 1
        elif ev.market == "IN_SME":
            sme_eligible += 1

        pdate = _primary_date(ev)
        if pdate is not None:
            eligible_dates.append(pdate)
            year_key = pdate[:4]
        else:
            year_key = "unknown"
        coverage_by_year[year_key] = coverage_by_year.get(year_key, 0) + 1

        for w in supported_wins:
            coverage_by_window[w] = coverage_by_window.get(w, 0) + 1

        ex_key = _exchange_bucket(ev)
        coverage_by_exchange[ex_key] = coverage_by_exchange.get(ex_key, 0) + 1

        out = ev.outcome
        assert out is not None and out.list_open_gain_pct is not None
        if out.list_open_gain_pct > 0.0:
            outcome_counts["positive"] += 1
        elif out.list_open_gain_pct < 0.0:
            outcome_counts["negative"] += 1
        elif out.list_open_gain_pct == 0.0 and out.open_label_status == STATUS_VERIFIED_FLAT:
            outcome_counts["verified_flat"] += 1

        for fname, present in flags.items():
            feature_hits.setdefault(fname, 0)
            if present:
                feature_hits[fname] += 1

    # Include non-quarantined missing-label universe count if no variant-specific source missingness occurred
    if variant in ("A_STRUCTURAL_BASELINE", "B_EXISTING_CONSOLIDATED_BENCHMARK") and source_missing_label_count == 0:
        outcome_counts["missing"] = sum(
            1
            for ev in ctx.events.values()
            if not ev.quarantined and not ev.identity_untrusted and not _has_clean_open_outcome(ev.outcome)
        )

    feature_completeness: dict[str, float | None] = (
        {k: round(v / float(eligible_unique_ipos), 6) for k, v in sorted(feature_hits.items())}
        if eligible_unique_ipos > 0
        else {}
    )

    quarantine_count = sum(1 for ev in ctx.events.values() if ev.quarantined or ev.identity_untrusted)
    quarantine_count = max(quarantine_count, ctx.raw_quarantine_count) if total_unique_ipos > 0 else ctx.raw_quarantine_count

    notes: list[str] = []
    if ctx.synthetic_excluded_count > 0:
        notes.append(f"Excluded {ctx.synthetic_excluded_count} synthetic_fixture record(s).")
    if ctx.non_india_excluded_count > 0:
        notes.append(f"Excluded {ctx.non_india_excluded_count} non-India record(s).")
    if source_missing_label_count > 0:
        notes.append(f"source_evidence_present_labels_missing:{source_missing_label_count}")
    if variant == "A_STRUCTURAL_BASELINE":
        notes.append(
            "Pre-issue structural baseline uses issue_size_m, lot_size, price_ref, and strict PIT indices.parquet context; zero subscription dependence."
        )
        if eligible_unique_ipos > 0 and (feature_completeness.get("price_band") or 0.0) < 1.0:
            notes.append(
                "Historical rows lacking price_low/price_high fall back to issue_price; RHP/DRHP filing import is needed for 100% pre-issue price_band and fresh_issue_pct provenance."
            )
    elif variant == "B_EXISTING_CONSOLIDATED_BENCHMARK":
        notes.append(
            "Existing 07d.1-research-v1 historical consolidated reference (ipos.audited-v2.parquet); raw_inputs_available=False and records are static historical_final_only/historical_timestamp_unknown."
        )
    elif variant == "E_VERIFIED_CONSOLIDATED_EXCHANGE" and not semantics_established:
        notes.append(
            "Consolidation semantics not established (requires verified identity + verified non-overlapping bid pools and denominator semantics)."
        )

    return CoverageReport(
        variant=variant,
        semantics_established=semantics_established,
        total_unique_ipos=total_unique_ipos,
        eligible_unique_ipos=eligible_unique_ipos,
        mainboard_eligible=mainboard_eligible,
        sme_eligible=sme_eligible,
        earliest_date=min(eligible_dates) if eligible_dates else None,
        latest_date=max(eligible_dates) if eligible_dates else None,
        coverage_by_year=dict(sorted(coverage_by_year.items())),
        coverage_by_window=coverage_by_window,
        coverage_by_exchange=dict(sorted(coverage_by_exchange.items())),
        outcome_counts=outcome_counts,
        feature_completeness=feature_completeness,
        quarantine_count=quarantine_count,
        effective_sample_size=eligible_unique_ipos,
        independent_listing_events=eligible_unique_ipos,
        notes=tuple(notes),
    )


def evaluate_variant_coverage(
    variant: str,
    *,
    reconstructed: Mapping[str, Any] | Sequence[Any] | None = None,
    identities: Any = None,
    observations: Iterable[SourceObservationRecord | Mapping[str, Any]] | None = None,
    filings: Iterable[FilingEvidenceRecord | Mapping[str, Any]] | None = None,
    config_dir: Path | str | None = None,
    audited_parquet: Path | str | None = None,
    indices: pd.DataFrame | None = None,
    holidays: Collection[date | str] = (),
    prepared_indices: PreparedIndexContext | None = None,
) -> CoverageReport:
    """Evaluate coverage for one candidate dataset variant strictly on unique IPO events."""
    if variant not in DATASET_VARIANTS:
        raise ValueError(f"Unknown dataset variant {variant!r}; expected one of {DATASET_VARIANTS}")
    ctx = _prepare_coverage_context(
        reconstructed=reconstructed,
        identities=identities,
        observations=observations,
        filings=filings,
        config_dir=config_dir,
        audited_parquet=audited_parquet,
        indices=indices,
        holidays=holidays,
        prepared_indices=prepared_indices,
    )
    return _evaluate_variant_with_context(variant, ctx)


def evaluate_all_variants(
    *,
    reconstructed: Mapping[str, Any] | Sequence[Any] | None = None,
    identities: Any = None,
    observations: Iterable[SourceObservationRecord | Mapping[str, Any]] | None = None,
    filings: Iterable[FilingEvidenceRecord | Mapping[str, Any]] | None = None,
    config_dir: Path | str | None = None,
    audited_parquet: Path | str | None = None,
    indices: pd.DataFrame | None = None,
    holidays: Collection[date | str] = (),
    prepared_indices: PreparedIndexContext | None = None,
) -> dict[str, CoverageReport]:
    """Evaluate all 7 candidate dataset variants on a shared reconciled IPO event context."""
    ctx = _prepare_coverage_context(
        reconstructed=reconstructed,
        identities=identities,
        observations=observations,
        filings=filings,
        config_dir=config_dir,
        audited_parquet=audited_parquet,
        indices=indices,
        holidays=holidays,
        prepared_indices=prepared_indices,
    )
    return {variant: _evaluate_variant_with_context(variant, ctx) for variant in DATASET_VARIANTS}


def extract_variant_split_records(
    variant: str,
    *,
    reconstructed: Mapping[str, Any] | Sequence[Any] | None = None,
    identities: Any = None,
    observations: Iterable[SourceObservationRecord | Mapping[str, Any]] | None = None,
    filings: Iterable[FilingEvidenceRecord | Mapping[str, Any]] | None = None,
    config_dir: Path | str | None = None,
    audited_parquet: Path | str | None = None,
    indices: pd.DataFrame | None = None,
    holidays: Collection[date | str] = (),
    prepared_indices: PreparedIndexContext | None = None,
) -> list[dict[str, Any]]:
    """Extract deduplicated eligible event records for `build_chronological_splits`."""
    if variant not in DATASET_VARIANTS:
        raise ValueError(f"Unknown dataset variant {variant!r}; expected one of {DATASET_VARIANTS}")
    ctx = _prepare_coverage_context(
        reconstructed=reconstructed,
        identities=identities,
        observations=observations,
        filings=filings,
        config_dir=config_dir,
        audited_parquet=audited_parquet,
        indices=indices,
        holidays=holidays,
        prepared_indices=prepared_indices,
    )
    out: list[dict[str, Any]] = []
    for cid in sorted(ctx.events):
        ev = ctx.events[cid]
        _, is_elig, _, _, supported_wins, _ = _evaluate_event_for_variant(variant, ev, ctx)
        if not is_elig:
            continue
        wins = _get_windows(ctx, ev)
        # Prefer pre_open cutoff when available, else earliest supported window cutoff
        chosen_win = "pre_open" if "pre_open" in supported_wins and wins["pre_open"].cutoff_utc else (supported_wins[0] if supported_wins else None)
        cutoff_utc = wins[chosen_win].cutoff_utc if chosen_win is not None else None
        out_utc = ev.outcome.outcome_available_utc if ev.outcome is not None else None
        if out_utc is None and ev.listing_date is not None:
            dt = listing_outcome_available_utc(ev.listing_date)
            out_utc = dt.isoformat() if dt is not None else None
        if cutoff_utc is None or out_utc is None:
            continue
        out.append({
            "canonical_ipo_id": ev.canonical_ipo_id,
            "market": ev.market,
            "window": chosen_win,
            "cutoff_utc": cutoff_utc,
            "outcome_available_utc": out_utc,
            "open_date": ev.open_date,
            "close_date": ev.close_date,
            "listing_date": ev.listing_date,
            "eligible": True,
        })
    return out


@dataclass(frozen=True)
class _SplitEvent:
    canonical_ipo_id: str
    market: str
    cutoff_utc: datetime
    outcome_available_utc: datetime


def _coerce_split_event(raw: Any, holiday_set: frozenset[date]) -> _SplitEvent | None:
    if isinstance(raw, Mapping):
        cid = str(raw.get("canonical_ipo_id") or raw.get("ipo_id") or "").strip()
        market = str(raw.get("market") or "").strip()
        eligible = raw.get("eligible", True)
        is_q = raw.get("is_quarantined", False)
        ev_class = str(raw.get("evidence_class") or "")
        raw_cpt = raw.get("cutoff_utc")
        raw_out = raw.get("outcome_available_utc")
        od = raw.get("open_date")
        cd = raw.get("close_date")
        ld = raw.get("listing_date")
        win = str(raw.get("window") or "pre_open")
    else:
        cid = str(getattr(raw, "canonical_ipo_id", "") or "").strip()
        elig_obj = getattr(raw, "eligibility", None)
        ident_obj = getattr(raw, "identity", None)
        out_obj = getattr(raw, "outcome", None)
        cutoff_obj = getattr(raw, "cutoff", None)
        market = str(
            getattr(ident_obj, "market", None)
            or getattr(raw, "market", "")
            or ""
        ).strip()
        eligible = getattr(elig_obj, "eligible", True) if elig_obj is not None else getattr(raw, "eligible", True)
        is_q = getattr(out_obj, "is_quarantined", False) if out_obj is not None else getattr(raw, "is_quarantined", False)
        ev_class = str(getattr(elig_obj, "evidence_class", "") or getattr(raw, "evidence_class", "") or "")
        raw_cpt = getattr(cutoff_obj, "cutoff_utc", None) if cutoff_obj is not None else getattr(raw, "cutoff_utc", None)
        raw_out = getattr(out_obj, "outcome_available_utc", None) if out_obj is not None else getattr(raw, "outcome_available_utc", None)
        od = getattr(ident_obj, "open_date", None) if ident_obj is not None else getattr(raw, "open_date", None)
        cd = getattr(ident_obj, "close_date", None) if ident_obj is not None else getattr(raw, "close_date", None)
        ld = getattr(ident_obj, "listing_date", None) if ident_obj is not None else getattr(raw, "listing_date", None)
        win = str(getattr(raw, "window", "pre_open") or "pre_open")

    if not cid or market not in INDIA_MARKETS or not eligible or is_q or ev_class == "synthetic_fixture":
        return None

    cpt_dt: datetime | None = ensure_aware_utc(raw_cpt, name="cutoff_utc") if raw_cpt is not None else None
    if cpt_dt is None and (od is not None or cd is not None or ld is not None):
        wins = resolve_prediction_windows(od, cd, ld, canonical_ipo_id=cid, holidays=holiday_set)
        w_spec = wins.get(win) or wins["pre_open"]
        if w_spec.available and w_spec.cutoff_utc:
            cpt_dt = ensure_aware_utc(w_spec.cutoff_utc, name="cutoff_utc")

    out_dt: datetime | None = ensure_aware_utc(raw_out, name="outcome_available_utc") if raw_out is not None else None
    if out_dt is None and ld is not None:
        out_dt = listing_outcome_available_utc(ld)

    if cpt_dt is None or out_dt is None:
        return None
    if out_dt <= cpt_dt:
        # Listing outcome cannot precede pre-listing cutoff; reject invalid/corrupted chronology.
        return None
    return _SplitEvent(
        canonical_ipo_id=cid,
        market=market,
        cutoff_utc=cpt_dt,
        outcome_available_utc=out_dt,
    )


def _period_key(dt_utc: datetime, step_by: str) -> tuple[tuple[int, ...], str]:
    ist_dt = dt_utc.astimezone(IST)
    if step_by == "year":
        return (ist_dt.year,), f"{ist_dt.year}"
    if step_by == "quarter":
        q = (ist_dt.month - 1) // 3 + 1
        return (ist_dt.year, q), f"{ist_dt.year}-Q{q}"
    if step_by == "month":
        return (ist_dt.year, ist_dt.month), f"{ist_dt.year}-{ist_dt.month:02d}"
    raise ValueError(f"Unsupported step_by={step_by!r}; expected 'year', 'quarter', or 'month'")


def build_chronological_splits(
    records: Iterable[Mapping[str, Any] | Any] | pd.DataFrame,
    *,
    min_train_events: int = 30,
    step_by: str = "year",
    holidays: Collection[date | str] = (),
) -> list[dict[str, Any]]:
    """Build strictly causal expanding-window chronological splits separated by market (`IN_MAIN` vs `IN_SME`).

    Guarantees:
    - Zero random splits.
    - Deduplication by `canonical_ipo_id` so multi-window snapshots never straddle folds.
    - Strict `outcome_available_utc < fold_cutoff_utc` for every training event.
    - Strict separation of `IN_MAIN` and `IN_SME`.
    """
    if min_train_events < 1:
        raise ValueError("min_train_events must be >= 1")
    if step_by not in ("year", "quarter", "month"):
        raise ValueError(f"Unsupported step_by={step_by!r}; expected 'year', 'quarter', or 'month'")

    holiday_set = frozenset(d for h in holidays if (d := coerce_date(h)) is not None)
    raw_items: Iterable[Any]
    if isinstance(records, pd.DataFrame):
        raw_items = records.to_dict(orient="records")
    else:
        raw_items = records

    # Deduplicate to one canonical event per (market, canonical_ipo_id), keeping earliest cutoff.
    dedup_by_market: dict[str, dict[str, _SplitEvent]] = {m: {} for m in VALID_MARKETS}
    for item in raw_items:
        ev = _coerce_split_event(item, holiday_set)
        if ev is None:
            continue
        bucket = dedup_by_market[ev.market]
        prev = bucket.get(ev.canonical_ipo_id)
        if prev is None or ev.cutoff_utc < prev.cutoff_utc:
            bucket[ev.canonical_ipo_id] = ev

    folds: list[dict[str, Any]] = []
    for market in VALID_MARKETS:
        market_events = sorted(
            dedup_by_market[market].values(),
            key=lambda e: (e.cutoff_utc, e.outcome_available_utc, e.canonical_ipo_id),
        )
        if not market_events:
            continue

        period_buckets: dict[tuple[tuple[int, ...], str], list[_SplitEvent]] = {}
        for ev in market_events:
            pk = _period_key(ev.cutoff_utc, step_by)
            period_buckets.setdefault(pk, []).append(ev)

        for pk_tuple, period_label in sorted(period_buckets.keys(), key=lambda item: item[0]):
            test_events = period_buckets[(pk_tuple, period_label)]
            fold_cutoff_utc = min(ev.cutoff_utc for ev in test_events)
            test_ids = {ev.canonical_ipo_id for ev in test_events}

            train_events = [
                ev
                for ev in market_events
                if ev.canonical_ipo_id not in test_ids and ev.outcome_available_utc < fold_cutoff_utc
            ]
            if len(train_events) < min_train_events or not test_events:
                continue

            train_ids = tuple(sorted(ev.canonical_ipo_id for ev in train_events))
            test_id_tuple = tuple(sorted(test_ids))
            assert set(train_ids).isdisjoint(set(test_id_tuple))
            max_train_out = max(ev.outcome_available_utc for ev in train_events)
            min_train_out = min(ev.outcome_available_utc for ev in train_events)
            max_test_cpt = max(ev.cutoff_utc for ev in test_events)
            assert max_train_out < fold_cutoff_utc

            folds.append({
                "fold_id": f"{market}:{period_label}",
                "market": market,
                "period": period_label,
                "step_by": step_by,
                "fold_cutoff_utc": fold_cutoff_utc.isoformat(),
                "train_count": len(train_ids),
                "test_count": len(test_id_tuple),
                "train_ids": train_ids,
                "test_ids": test_id_tuple,
                "train_earliest_outcome_utc": min_train_out.isoformat(),
                "train_latest_outcome_utc": max_train_out.isoformat(),
                "test_earliest_cutoff_utc": fold_cutoff_utc.isoformat(),
                "test_latest_cutoff_utc": max_test_cpt.isoformat(),
                "strict_pit_verified": True,
            })

    return folds


__all__ = [
    "SUBSCRIPTION_WINDOWS",
    "build_chronological_splits",
    "evaluate_all_variants",
    "evaluate_variant_coverage",
    "extract_variant_split_records",
]
