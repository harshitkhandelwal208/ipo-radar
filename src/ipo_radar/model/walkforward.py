"""Walk-forward engine: for each test year, models trained only on IPOs listed before that year predict the IPOs listed
in it. Used by the experiments, by the skill flags saved in the bundle, and by the evaluation report.

Baselines are per segment and do not depend on the routing, so every design is scored against the same yardsticks:
the segment's training median (open and close), its training base rate, and a ridge on log total subscription.
"""
from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ipo_radar.data import label_audit as LA
from ipo_radar.model import cutoffs, features as F
from ipo_radar.model.design import SEGMENTS, SET_MARKETS, Design, segment_of
from ipo_radar.model.fitting import adjust_intervals, calibrate_prob, fit_stage, raw_components, shrink_quantiles

LIN_FEATURE = {"day1": "log_sub_total_d1", "day2": "log_sub_total_d2", "close": "log_sub_total"}
RIDGE_ALPHA = 10.0
MIN_RIDGE_ROWS = 30
RECORD_COLS = ["stage", "year", "market", "segment", "set", "ipo_id", "open_y", "close_y", "p10", "p50", "p90",
               "p_pos", "close_p50", "med_open", "med_close", "base_pos", "lin_open"]
PRIMARY_SCOPES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("IN_MAIN", ("IN_MAIN",), "primary"),
    ("IN_SME", ("IN_SME",), "primary"),
)


@dataclass(frozen=True)
class StrictPitFold:
    """Single chronological `(scope, stage, year, cutoff_month)` strict PIT evaluation block."""

    scope: str
    scope_kind: str
    markets: tuple[str, ...]
    stage: str
    year: int
    period: tuple[int, int]
    fold_cutoff_utc: datetime
    tr_base: pd.DataFrame
    tr_stage: pd.DataFrame
    te_grp: pd.DataFrame
    vocab: F.Vocab
    X_tr: pd.DataFrame
    X_te: pd.DataFrame


@dataclass(frozen=True)
class StrictPitUnknownSlice:
    """Unknown-cutoff rows excluded from strict PIT evaluation and held separately."""

    scope: str
    scope_kind: str
    stage: str
    year: int
    te_unknown: pd.DataFrame
    tr_unk_base: pd.DataFrame


@dataclass
class StrictPitSplits:
    """Unified strict PIT evaluation bundle shared by baselines and ML challenger models."""

    base: pd.DataFrame
    usable: pd.DataFrame
    expanded: pd.DataFrame
    folds: list[StrictPitFold]
    unknown_slices: list[StrictPitUnknownSlice]
    split_manifest: list[dict[str, object]]


def outcome_timestamps_utc(df: pd.DataFrame) -> list[datetime | None]:
    """Resolve earliest UTC instant when each row's opening outcome is genuinely known."""
    if df.empty or "listing_date" not in df.columns:
        return [None] * len(df)
    return [cutoffs.listing_outcome_available_utc(d) for d in df["listing_date"]]


def stage_cutoff_timestamps_utc(
    df: pd.DataFrame,
    stage: str,
    *,
    holidays: Collection[date] = (),
) -> list[datetime | None]:
    """Resolve point-in-time UTC prediction cutoff for each row at `stage` (`None` when schedule missing)."""
    if df.empty:
        return []
    od_vals = df["open_date"] if "open_date" in df.columns else [None] * len(df)
    cd_vals = df["close_date"] if "close_date" in df.columns else [None] * len(df)
    ld_vals = df["listing_date"] if "listing_date" in df.columns else [None] * len(df)
    return [
        cutoffs.compute_issue_cutoffs(od, cd, ld, holidays=holidays)[stage].cutoff_utc
        for od, cd, ld in zip(od_vals, cd_vals, ld_vals)
    ]


def strict_pit_train_mask(
    outcome_utcs: Sequence[datetime | None],
    fold_cutoff_utc: datetime,
) -> np.ndarray:
    """Strictly enforce `training_outcome_available_utc < fold_cutoff_utc` (excludes `None` and equality)."""
    bound = cutoffs.normalize_utc(fold_cutoff_utc)
    return np.array([(ts is not None and ts < bound) for ts in outcome_utcs], dtype=bool)


def apply_fold_vocab(X_stage: pd.DataFrame, raw_rows: pd.DataFrame, vocab: F.Vocab) -> pd.DataFrame:
    """Apply training-fold `Vocab` strictly to categorical columns (`sector`, `exchange`) of `X_stage`."""
    out = X_stage.copy()
    top_sectors = set(vocab.sectors)
    if "sector" in out.columns:
        sec_vals = [
            None if pd.isna(x) else (str(x) if str(x) in top_sectors else F.OTHER)
            for x in raw_rows["sector"]
        ]
        out["sector"] = pd.Categorical(sec_vals, categories=[*vocab.sectors, F.OTHER])
    if "exchange" in out.columns:
        ex_vals = [
            None if pd.isna(x) else (str(x) if str(x) in vocab.exchanges else None)
            for x in raw_rows["exchange"]
        ]
        out["exchange"] = pd.Categorical(ex_vals, categories=list(vocab.exchanges))
    return out


def iter_pit_cutoff_groups(
    te_rows: pd.DataFrame,
    stage: str,
    *,
    holidays: Collection[date] = (),
) -> tuple[list[tuple[tuple[int, int], datetime, pd.DataFrame]], pd.DataFrame]:
    """Split `te_rows` into chronological `(cutoff_year, cutoff_month)` groups and unknown-cutoff rows.

    Each returned group `(period_key, min_cutoff_utc, group_df)` guarantees that every row inside `group_df`
    has a known `cutoff_utc >= min_cutoff_utc`, so training only on outcomes `< min_cutoff_utc` strictly
    satisfies `training_outcome_available_utc < prediction_cutoff_utc` for every prediction in the group.
    Rows lacking a valid cutoff are returned separately and never silently mixed into strict PIT groups.
    """
    if te_rows.empty:
        return [], te_rows.copy()
    cpts = stage_cutoff_timestamps_utc(te_rows, stage, holidays=holidays)
    known_idx: list[int] = []
    unk_idx: list[int] = []
    periods: list[tuple[int, int]] = []
    known_cpts: list[datetime] = []
    for pos, cpt in enumerate(cpts):
        if cpt is None:
            unk_idx.append(pos)
        else:
            known_idx.append(pos)
            ist_dt = cpt.astimezone(cutoffs.IST)
            periods.append((ist_dt.year, ist_dt.month))
            known_cpts.append(cpt)

    unknown_df = te_rows.iloc[unk_idx].copy() if unk_idx else te_rows.iloc[0:0].copy()
    if not known_idx:
        return [], unknown_df

    known_df = te_rows.iloc[known_idx].copy()
    known_df["_cutoff_utc"] = known_cpts
    buckets: dict[tuple[int, int], list[tuple[int, datetime]]] = {}
    for local_i, (pk, cpt) in enumerate(zip(periods, known_cpts)):
        buckets.setdefault(pk, []).append((local_i, cpt))

    groups: list[tuple[tuple[int, int], datetime, pd.DataFrame]] = []
    for pk in sorted(buckets):
        items = buckets[pk]
        min_cpt = min(cpt for _, cpt in items)
        sub_df = known_df.iloc[[idx for idx, _ in items]].copy()
        groups.append((pk, min_cpt, sub_df))
    return groups, unknown_df


def expanded_frame(
    base: pd.DataFrame,
    *,
    history: pd.DataFrame | None = None,
    indices: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The base table with a row id and segment, and its one-row-per-stage point-in-time expansion."""
    base = base.reset_index(drop=True).copy()
    base["_row"] = np.arange(len(base))
    base["segment"] = [segment_of(m) for m in base["market"].astype(str)]
    hist_pool = base if history is None else history
    return base, F.asof_expand(base, history=hist_pool, indices=indices)


def filter_duplicate_fold_rows(tr: pd.DataFrame, te: pd.DataFrame) -> pd.DataFrame:
    """Prevent duplicate canonical IPO records (e.g. '#2'/'#3' aliases) from straddling train and test folds."""
    if tr.empty or te.empty or "ipo_id" not in tr.columns or "ipo_id" not in te.columns:
        return te
    tr_ids = {F.canonical_ipo_id(x) for x in tr["ipo_id"] if F.canonical_ipo_id(x)}
    if not tr_ids:
        return te
    keep = [F.canonical_ipo_id(x) not in tr_ids for x in te["ipo_id"]]
    return te.loc[keep]


def prepare_strict_pit_splits(
    df: pd.DataFrame,
    *,
    indices: pd.DataFrame | None = None,
    scopes: Sequence[tuple[str, tuple[str, ...], str]] = PRIMARY_SCOPES,
    stages: Sequence[str] = F.STAGES,
    years: Sequence[int] = (2022, 2023, 2024, 2025, 2026),
    holidays: Collection[date] = (),
) -> StrictPitSplits:
    """Create canonical strict PIT splits shared identically across baselines and challenger models."""
    base = LA.validate_training_frame(df, source_label="strict pit splits")
    idx_df = indices if indices is not None else F._default_indices()
    usable = base[base["listing_date"].notna()].reset_index(drop=True).copy()
    usable["_list_year"] = pd.to_datetime(usable["listing_date"]).dt.year
    usable["_out_utc"] = outcome_timestamps_utc(usable)

    expanded = F.asof_expand(usable, history=usable, indices=idx_df, holidays=holidays)
    expanded["_out_utc"] = outcome_timestamps_utc(expanded)

    # Precompute vocab-independent numeric matrices once per stage for speed and exact parity.
    empty_vocab = F.Vocab((), ())
    stage_X_all: dict[str, pd.DataFrame] = {}
    stage_rows_all: dict[str, pd.DataFrame] = {}
    for st in stages:
        st_rows = expanded[expanded["as_of"] == st]
        stage_rows_all[st] = st_rows
        stage_X_all[st] = F.design(st_rows, st, empty_vocab) if not st_rows.empty else pd.DataFrame()

    folds: list[StrictPitFold] = []
    unknown_slices: list[StrictPitUnknownSlice] = []
    split_manifest: list[dict[str, object]] = []

    for scope_name, markets, scope_kind in scopes:
        scope_base = usable[usable["market"].astype(str).isin(markets)].copy()
        scope_base_out = list(scope_base["_out_utc"])

        for year in years:
            jan1_utc = cutoffs.ist_to_utc(date(int(year), 1, 1), time(0, 0))[1]
            tr_unk_base = scope_base[strict_pit_train_mask(scope_base_out, jan1_utc)]

            for stage in stages:
                st_all = stage_rows_all[stage]
                rows = st_all[st_all["market"].astype(str).isin(markets)].copy()
                if rows.empty:
                    continue
                rows_out = list(rows["_out_utc"])
                te_raw = rows[(rows["_list_year"] == year) & rows[F.TARGET_OPEN].notna()].copy()
                if te_raw.empty:
                    continue

                groups, te_unknown = iter_pit_cutoff_groups(te_raw, stage, holidays=holidays)
                te_unknown = filter_duplicate_fold_rows(tr_unk_base, te_unknown)
                if not te_unknown.empty:
                    unknown_slices.append(StrictPitUnknownSlice(
                        scope=scope_name,
                        scope_kind=scope_kind,
                        stage=stage,
                        year=int(year),
                        te_unknown=te_unknown,
                        tr_unk_base=tr_unk_base,
                    ))

                X_stage_scope = stage_X_all[stage]
                open_arr = rows[F.TARGET_OPEN].notna().to_numpy()

                for period_key, fold_cutoff_utc, te_grp in groups:
                    tr_base_mask = strict_pit_train_mask(scope_base_out, fold_cutoff_utc)
                    tr_base_pit = scope_base[tr_base_mask]
                    te_grp = filter_duplicate_fold_rows(tr_base_pit, te_grp)
                    if te_grp.empty:
                        continue

                    vocab = F.fit_vocab(tr_base_pit) if not tr_base_pit.empty else F.Vocab((), ())
                    tr_stage_mask = strict_pit_train_mask(rows_out, fold_cutoff_utc) & open_arr
                    tr_stage_pit = rows.loc[tr_stage_mask]
                    te_cids = {F.canonical_ipo_id(x) for x in te_grp["ipo_id"] if F.canonical_ipo_id(x)}
                    if te_cids and not tr_stage_pit.empty:
                        keep_tr = [F.canonical_ipo_id(x) not in te_cids for x in tr_stage_pit["ipo_id"]]
                        tr_stage_pit = tr_stage_pit.loc[keep_tr]

                    X_tr = apply_fold_vocab(X_stage_scope.loc[tr_stage_pit.index], tr_stage_pit, vocab) if not tr_stage_pit.empty else pd.DataFrame()
                    X_te = apply_fold_vocab(X_stage_scope.loc[te_grp.index], te_grp, vocab)

                    folds.append(StrictPitFold(
                        scope=scope_name,
                        scope_kind=scope_kind,
                        markets=tuple(markets),
                        stage=stage,
                        year=int(year),
                        period=period_key,
                        fold_cutoff_utc=fold_cutoff_utc,
                        tr_base=tr_base_pit,
                        tr_stage=tr_stage_pit,
                        te_grp=te_grp,
                        vocab=vocab,
                        X_tr=X_tr,
                        X_te=X_te,
                    ))
                    split_manifest.append({
                        "scope": scope_name,
                        "stage": stage,
                        "year": int(year),
                        "cutoff_period": f"{period_key[0]}-{period_key[1]:02d}",
                        "fold_cutoff_utc": fold_cutoff_utc.isoformat(),
                        "n_train_base": int(len(tr_base_pit)),
                        "n_train_open": int(len(tr_stage_pit)),
                        "n_test_pit": int(len(te_grp)),
                        "n_unknown_in_cell": int(len(te_unknown)),
                    })

    return StrictPitSplits(
        base=base,
        usable=usable,
        expanded=expanded,
        folds=folds,
        unknown_slices=unknown_slices,
        split_manifest=split_manifest,
    )


def _ridge(tr: pd.DataFrame, te: pd.DataFrame, stage: str, vocab: F.Vocab) -> np.ndarray:
    """Ridge on log total subscription (the stage's own total snapshot). NaN where the stage has no such input."""
    out = np.full(len(te), np.nan)
    feat = LIN_FEATURE.get(stage)
    if feat is None:
        return out
    tr_open = tr[tr[F.TARGET_OPEN].notna()]
    x_tr = F.design(tr_open, stage, vocab)[[feat]]
    ok = x_tr[feat].notna().to_numpy()
    if ok.sum() < MIN_RIDGE_ROWS:
        return out
    model = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    model.fit(x_tr[ok], F.to_model_scale(tr_open[F.TARGET_OPEN].to_numpy(float)[ok]))
    x_te = F.design(te, stage, vocab)[[feat]]
    has = x_te[feat].notna().to_numpy()
    if has.any():
        out[has] = F.from_model_scale(model.predict(x_te[has]))
    return out


def baselines(tr_all: pd.DataFrame, te: pd.DataFrame, stage: str, vocab: F.Vocab) -> pd.DataFrame:
    """Per test row: segment training median (open, close), base rate of opening above the issue price, and the
    ridge prediction. Only rows of the same segment as the training rows are used."""
    out = pd.DataFrame(index=te.index, columns=["med_open", "med_close", "base_pos", "lin_open"], dtype=float)
    for seg in SEGMENTS:
        t = te[te["segment"] == seg]
        tr = tr_all[tr_all["segment"] == seg]
        if t.empty or tr.empty:
            continue
        o = tr[tr[F.TARGET_OPEN].notna()][F.TARGET_OPEN].to_numpy(float)
        c = tr[tr[F.TARGET_CLOSE].notna()][F.TARGET_CLOSE].to_numpy(float)
        out.loc[t.index, "med_open"] = np.median(o) if len(o) else np.nan
        out.loc[t.index, "med_close"] = np.median(c) if len(c) else np.nan
        out.loc[t.index, "base_pos"] = float((o > 0).mean()) if len(o) else np.nan
        out.loc[t.index, "lin_open"] = _ridge(tr, t, stage, vocab)
    return out


def run_walk(base: pd.DataFrame, spec: Design, years: Sequence[int], seeds: Sequence[int], quick: bool,
             params: dict | None = None, stages: Sequence[str] = F.STAGES, keep_models: bool = False,
             indices: pd.DataFrame | None = None, *, strict_pit: bool = False) -> tuple[pd.DataFrame, dict]:
    """Out-of-sample records for each test year, stage and routed model set.

    When `strict_pit=True`, uses exact cutoff-aware chronological folds (`prepare_strict_pit_splits`)
    and excludes unknown-cutoff rows. When `strict_pit=False`, preserves one model per `(year, stage, set)`
    with conservative cross-year boundaries (`outcome_utc < min(fold_cutoffs, Jan 1)`).
    """
    if strict_pit:
        recs_strict: list[pd.DataFrame] = []
        for set_name in spec.sets_used():
            segs = [g for g, name in spec.routing.items() if name == set_name]
            if not segs:
                continue
            splits = prepare_strict_pit_splits(
                base,
                indices=indices,
                scopes=((set_name, tuple(SET_MARKETS[set_name]), "walkforward"),),
                stages=stages,
                years=years,
            )
            for fold in splits.folds:
                tr_open = fold.tr_stage
                te_grp = fold.te_grp[fold.te_grp["market"].astype(str).isin(SET_MARKETS[set_name])]
                te_grp = te_grp[te_grp["segment"].isin(segs)] if "segment" in te_grp.columns else te_grp
                if te_grp.empty:
                    continue
                sm = fit_stage(tr_open, fold.stage, fold.vocab, spec, seeds, quick, params)
                if sm is None:
                    continue
                comp = raw_components(sm, F.design(te_grp, fold.stage, fold.vocab))
                te_segs = [segment_of(m) for m in te_grp["market"].astype(str)]
                lo, hi = adjust_intervals(sm.conf, comp["p10"], comp["p50"], comp["p90"], te_segs)
                bl_base = tr_open.copy()
                bl_base["segment"] = [segment_of(m) for m in bl_base["market"].astype(str)]
                te_bl = te_grp.copy()
                te_bl["segment"] = te_segs
                bl = baselines(bl_base, te_bl, fold.stage, fold.vocab)
                recs_strict.append(pd.DataFrame({
                    "stage": fold.stage, "year": fold.year, "market": te_grp["market"].astype(str).to_numpy(),
                    "segment": np.array(te_segs, dtype=object), "set": set_name,
                    "ipo_id": te_grp["ipo_id"].astype(str).to_numpy(), "open_y": te_grp[F.TARGET_OPEN].to_numpy(float),
                    "close_y": te_grp[F.TARGET_CLOSE].to_numpy(float), "p10": lo, "p50": comp["p50"], "p90": hi,
                    "p_pos": calibrate_prob(sm, comp["prob_raw"]), "close_p50": comp["close"],
                    "med_open": bl["med_open"].to_numpy(float), "med_close": bl["med_close"].to_numpy(float),
                    "base_pos": bl["base_pos"].to_numpy(float), "lin_open": bl["lin_open"].to_numpy(float),
                }))
        return (pd.concat(recs_strict, ignore_index=True) if recs_strict else pd.DataFrame(columns=RECORD_COLS)), {}

    base, expanded = expanded_frame(base, history=base, indices=indices)
    base_out_utcs = outcome_timestamps_utc(base)
    exp_out_utcs = outcome_timestamps_utc(expanded)
    recs: list[pd.DataFrame] = []
    models: dict = {}
    for year in years:
        jan1_utc = cutoffs.ist_to_utc(date(int(year), 1, 1), time(0, 0))[1]
        base_te = base[base["listing_date"].dt.year == year]
        yr_cpts = [
            cpt
            for st in stages
            for cpt in stage_cutoff_timestamps_utc(base_te, st)
            if cpt is not None
        ]
        vocab_bound = min([jan1_utc, *yr_cpts]) if yr_cpts else jan1_utc
        vocab_mask = (base["listing_date"].dt.year < year).to_numpy() & strict_pit_train_mask(base_out_utcs, vocab_bound)
        vocab = F.fit_vocab(base.loc[vocab_mask])
        for stage in stages:
            stage_mask = (expanded["as_of"] == stage).to_numpy()
            rows = expanded[stage_mask]
            rows_out_utcs = [u for u, keep in zip(exp_out_utcs, stage_mask) if keep]
            listed = rows["listing_date"].dt.year
            te_raw = rows[listed == year]
            st_cpts = [c for c in stage_cutoff_timestamps_utc(te_raw, stage) if c is not None]
            fold_bound = min([jan1_utc, *st_cpts]) if st_cpts else jan1_utc
            tr_mask = (listed < year).to_numpy() & strict_pit_train_mask(rows_out_utcs, fold_bound)
            tr_all = rows.loc[tr_mask]
            te_all = filter_duplicate_fold_rows(tr_all, te_raw)
            if te_all.empty:
                continue
            for set_name in spec.sets_used():
                segs = [g for g, name in spec.routing.items() if name == set_name]
                te = te_all[te_all["segment"].isin(segs)]
                if not segs or te.empty:
                    continue
                tr = tr_all[tr_all["market"].astype(str).isin(SET_MARKETS[set_name])]
                sm = fit_stage(tr, stage, vocab, spec, seeds, quick, params)
                if sm is None:
                    continue
                if keep_models:
                    models[(set_name, stage, year)] = sm
                comp = raw_components(sm, F.design(te, stage, vocab))
                lo, hi = adjust_intervals(sm.conf, comp["p10"], comp["p50"], comp["p90"],
                                          te["segment"].tolist())
                bl = baselines(tr_all, te, stage, vocab)
                recs.append(pd.DataFrame({
                    "stage": stage, "year": year, "market": te["market"].astype(str).to_numpy(),
                    "segment": te["segment"].to_numpy(object), "set": set_name,
                    "ipo_id": te["ipo_id"].astype(str).to_numpy(), "open_y": te[F.TARGET_OPEN].to_numpy(float),
                    "close_y": te[F.TARGET_CLOSE].to_numpy(float), "p10": lo, "p50": comp["p50"], "p90": hi,
                    "p_pos": calibrate_prob(sm, comp["prob_raw"]), "close_p50": comp["close"],
                    "med_open": bl["med_open"].to_numpy(float), "med_close": bl["med_close"].to_numpy(float),
                    "base_pos": bl["base_pos"].to_numpy(float), "lin_open": bl["lin_open"].to_numpy(float),
                }))
    records = pd.concat(recs, ignore_index=True) if recs else pd.DataFrame(columns=RECORD_COLS)
    return records, models


def apply_shrink(records: pd.DataFrame, shrink: dict[str, float]) -> pd.DataFrame:
    """Records with the open-gain median blended toward each segment's training median (fitting.shrink_quantiles).
    Stages without a weight keep w = 1. Close-gain predictions are unchanged."""
    if records.empty or not shrink:
        return records.copy()
    out = records.copy()
    w = out["stage"].map(lambda s: shrink.get(s, 1.0)).to_numpy(float)
    med = out["med_open"].to_numpy(float)
    p10, p50, p90 = (out[c].to_numpy(float) for c in ("p10", "p50", "p90"))
    ok = np.isfinite(med) & np.isfinite(p50)
    n10, n50, n90 = shrink_quantiles(p10, p50, p90, w, np.where(ok, med, p50))
    keep = ~ok | (w == 1.0)
    out["p10"] = np.where(keep, p10, n10)
    out["p50"] = np.where(keep, p50, n50)
    out["p90"] = np.where(keep, p90, n90)
    return out
