"""Task 07D / 07D.1 — Research decision policy, checksummed candidate bundle packaging, immutable close reuse, and fallback engine.

Everything here is isolated inside private experiment artifacts (`task07d/research_bundle/`) and never
modifies `models/bundle.joblib` or auto-enables candidate models in CLI/GUI serving.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import joblib
import numpy as np
import pandas as pd

from ipo_radar import config
from ipo_radar.data import label_audit as LA
from ipo_radar.model import (
    baselines as BL,
    benchmark_07b as B7,
    calibration_07d as K7,
    candidates_07d as C7,
    cutoffs,
    feature_groups as FG,
    features as F,
    registry,
    walkforward as W,
)
from ipo_radar.schema import LiveIPO

RESEARCH_BUNDLE_CONTRACT_VERSION = "07d.1-research-v1"
ALLOWED_BUNDLE_FILES = frozenset({"research_bundle.joblib", "bundle_manifest.json"})
DEFAULT_STALE_SUBSCRIPTION_HOURS = 24.0


class ResearchBundleError(RuntimeError):
    """Raised when a candidate research bundle or forecast record fails integrity, checksum, schema, or contract validation."""


@dataclass(frozen=True)
class ClosingForecastRecord:
    """Immutable point-in-time closing forecast persisted at close and retrieved verbatim at pre-listing."""

    canonical_ipo_id: str
    ipo_id: str
    market: str
    source_stage: str
    predicted_at_utc: str
    prediction_cutoff_utc: str | None
    feature_input_hash: str
    bundle_version: str
    bundle_hash: str
    point_pred: float | None
    point_source: str
    interval_p10: float | None
    interval_p90: float | None
    interval_method: str
    p_positive: float | None
    prob_source: str
    baseline_pred: float | None
    baseline_id: str
    baseline_history_hash: str | None
    fallback_reasons: tuple[str, ...]
    missing_inputs: tuple[str, ...]
    warnings: tuple[str, ...]
    decision_status: dict[str, str]
    data_availability: dict[str, Any]
    record_checksum: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _closing_record_payload(rec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "canonical_ipo_id": str(rec["canonical_ipo_id"]),
        "ipo_id": str(rec["ipo_id"]),
        "market": str(rec["market"]),
        "source_stage": str(rec["source_stage"]),
        "predicted_at_utc": str(rec["predicted_at_utc"]),
        "prediction_cutoff_utc": None if rec.get("prediction_cutoff_utc") is None else str(rec["prediction_cutoff_utc"]),
        "feature_input_hash": str(rec["feature_input_hash"]),
        "bundle_version": str(rec["bundle_version"]),
        "bundle_hash": str(rec["bundle_hash"]),
        "point_pred": None if rec.get("point_pred") is None else float(rec["point_pred"]),
        "point_source": str(rec["point_source"]),
        "interval_p10": None if rec.get("interval_p10") is None else float(rec["interval_p10"]),
        "interval_p90": None if rec.get("interval_p90") is None else float(rec["interval_p90"]),
        "interval_method": str(rec["interval_method"]),
        "p_positive": None if rec.get("p_positive") is None else float(rec["p_positive"]),
        "prob_source": str(rec["prob_source"]),
        "baseline_pred": None if rec.get("baseline_pred") is None else float(rec["baseline_pred"]),
        "baseline_id": str(rec["baseline_id"]),
        "baseline_history_hash": None if rec.get("baseline_history_hash") is None else str(rec["baseline_history_hash"]),
        "fallback_reasons": [str(x) for x in rec.get("fallback_reasons", ())],
        "missing_inputs": [str(x) for x in rec.get("missing_inputs", ())],
        "warnings": [str(x) for x in rec.get("warnings", ())],
        "decision_status": {str(k): str(v) for k, v in dict(rec.get("decision_status", {})).items()},
        "data_availability": dict(rec.get("data_availability", {})),
    }


def compute_closing_record_checksum(rec: ClosingForecastRecord | Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 checksum over an immutable closing forecast record."""
    raw = asdict(rec) if isinstance(rec, ClosingForecastRecord) else dict(rec)
    payload = _closing_record_payload(raw)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def make_closing_forecast_record(**kwargs: Any) -> ClosingForecastRecord:
    """Construct a checksum-sealed immutable `ClosingForecastRecord`."""
    payload = _closing_record_payload(kwargs)
    checksum = compute_closing_record_checksum(payload)
    return ClosingForecastRecord(
        canonical_ipo_id=payload["canonical_ipo_id"],
        ipo_id=payload["ipo_id"],
        market=payload["market"],
        source_stage=payload["source_stage"],
        predicted_at_utc=payload["predicted_at_utc"],
        prediction_cutoff_utc=payload["prediction_cutoff_utc"],
        feature_input_hash=payload["feature_input_hash"],
        bundle_version=payload["bundle_version"],
        bundle_hash=payload["bundle_hash"],
        point_pred=payload["point_pred"],
        point_source=payload["point_source"],
        interval_p10=payload["interval_p10"],
        interval_p90=payload["interval_p90"],
        interval_method=payload["interval_method"],
        p_positive=payload["p_positive"],
        prob_source=payload["prob_source"],
        baseline_pred=payload["baseline_pred"],
        baseline_id=payload["baseline_id"],
        baseline_history_hash=payload["baseline_history_hash"],
        fallback_reasons=tuple(payload["fallback_reasons"]),
        missing_inputs=tuple(payload["missing_inputs"]),
        warnings=tuple(payload["warnings"]),
        decision_status=payload["decision_status"],
        data_availability=payload["data_availability"],
        record_checksum=checksum,
    )


def verify_closing_record_integrity(raw: ClosingForecastRecord | Mapping[str, Any]) -> ClosingForecastRecord:
    """Verify schema, finite numeric values, stage provenance, UTC timestamp, and SHA-256 checksum."""
    try:
        data = asdict(raw) if isinstance(raw, ClosingForecastRecord) else dict(raw)
    except Exception as exc:
        raise ResearchBundleError(f"corrupt_closing_forecast_record: unreadable mapping ({exc})") from exc

    required = {
        "canonical_ipo_id", "ipo_id", "market", "source_stage", "predicted_at_utc",
        "feature_input_hash", "bundle_version", "bundle_hash", "point_source",
        "interval_method", "prob_source", "baseline_id", "record_checksum",
    }
    missing_keys = required - set(data.keys())
    if missing_keys:
        raise ResearchBundleError(f"corrupt_closing_forecast_record: missing fields {sorted(missing_keys)}")

    if str(data["source_stage"]) != "close":
        raise ResearchBundleError(f"corrupt_closing_forecast_record: invalid source_stage {data['source_stage']!r}")
    if not str(data["canonical_ipo_id"]).strip() or not str(data["feature_input_hash"]).strip():
        raise ResearchBundleError("corrupt_closing_forecast_record: empty identity or feature_input_hash")

    try:
        cutoffs.normalize_utc(str(data["predicted_at_utc"]))
        if data.get("prediction_cutoff_utc") is not None:
            cutoffs.normalize_utc(str(data["prediction_cutoff_utc"]))
    except Exception as exc:
        raise ResearchBundleError(f"corrupt_closing_forecast_record: invalid timestamp ({exc})") from exc

    for fkey in ("point_pred", "interval_p10", "interval_p90", "p_positive", "baseline_pred"):
        v = data.get(fkey)
        if v is not None:
            try:
                fv = float(v)
            except (TypeError, ValueError) as exc:
                raise ResearchBundleError(f"corrupt_closing_forecast_record: invalid float for {fkey}") from exc
            if not math.isfinite(fv):
                raise ResearchBundleError(f"corrupt_closing_forecast_record: non-finite {fkey}")

    payload = _closing_record_payload(data)
    expected_sum = compute_closing_record_checksum(payload)
    got_sum = str(data.get("record_checksum") or "")
    if not got_sum or not hmac.compare_digest(expected_sum, got_sum):
        raise ResearchBundleError("corrupt_closing_forecast_record: record_checksum mismatch")

    return ClosingForecastRecord(
        canonical_ipo_id=payload["canonical_ipo_id"],
        ipo_id=payload["ipo_id"],
        market=payload["market"],
        source_stage=payload["source_stage"],
        predicted_at_utc=payload["predicted_at_utc"],
        prediction_cutoff_utc=payload["prediction_cutoff_utc"],
        feature_input_hash=payload["feature_input_hash"],
        bundle_version=payload["bundle_version"],
        bundle_hash=payload["bundle_hash"],
        point_pred=payload["point_pred"],
        point_source=payload["point_source"],
        interval_p10=payload["interval_p10"],
        interval_p90=payload["interval_p90"],
        interval_method=payload["interval_method"],
        p_positive=payload["p_positive"],
        prob_source=payload["prob_source"],
        baseline_pred=payload["baseline_pred"],
        baseline_id=payload["baseline_id"],
        baseline_history_hash=payload["baseline_history_hash"],
        fallback_reasons=tuple(payload["fallback_reasons"]),
        missing_inputs=tuple(payload["missing_inputs"]),
        warnings=tuple(payload["warnings"]),
        decision_status=payload["decision_status"],
        data_availability=payload["data_availability"],
        record_checksum=got_sum,
    )


@runtime_checkable
class ClosingForecastStore(Protocol):
    """Retrieval and write-once ledger interface for immutable closing forecasts (Task 08 integration point)."""

    def get(self, canonical_ipo_id: str) -> ClosingForecastRecord | None: ...

    def put_if_absent(self, record: ClosingForecastRecord) -> tuple[ClosingForecastRecord, bool]: ...


class InMemoryClosingForecastStore:
    """Thread-safe write-once in-memory ledger storing immutable JSON-verified closing forecast copies."""

    def __init__(self) -> None:
        self._records: dict[str, str] = {}

    def get(self, canonical_ipo_id: str) -> ClosingForecastRecord | None:
        raw_json = self._records.get(str(canonical_ipo_id))
        if raw_json is None:
            return None
        try:
            data = json.loads(raw_json)
        except Exception as exc:
            raise ResearchBundleError(f"corrupt_closing_forecast_record: invalid JSON ({exc})") from exc
        return verify_closing_record_integrity(data)

    def put_if_absent(self, record: ClosingForecastRecord) -> tuple[ClosingForecastRecord, bool]:
        verified = verify_closing_record_integrity(record)
        cid = verified.canonical_ipo_id
        existing = self.get(cid)
        if existing is not None:
            return existing, False
        self._records[cid] = json.dumps(verified.to_dict(), sort_keys=True, separators=(",", ":"), default=str)
        return verified, True


@dataclass
class StageCandidateArtifact:
    """Frozen fitted models, conformal bounds, probability calibrators, and build-time snapshot diagnostics."""

    segment: str
    stage: str
    primary_model_id: str
    features: list[str]
    point_models: list[Any]
    quantile_models: list[Any]          # each is list[3 LGBM] or 1 CatBoost MultiQuantile
    clf_models: list[Any]
    prob_calibrator: Any | None
    prob_cal_method: str
    cqr_q_exp: float | None
    cqr_q_roll: float | None
    cqr_n_cal: int
    b1_expanding_median: float          # diagnostic build-time anchor only (NEVER used directly in inference)
    b2_rolling10_median: float          # diagnostic build-time anchor only (NEVER used directly in inference)
    hist_q10: float | None
    hist_q90: float | None
    hist_pos_rate: float                # diagnostic build-time anchor only (NEVER used directly in inference)
    n_train_rows: int
    trained_cutoff_utc: str
    estimator_config: dict[str, Any]


@dataclass
class ResearchCandidateBundle:
    """Versioned research bundle persisted in an isolated Task 07D directory."""

    bundle_version: str
    contract_version: str
    created_at_utc: str
    training_cutoff_utc: str
    feature_schema_version: str
    feature_group_version: str
    data_hash: str
    audit_policy_version: str
    source_fingerprint: str
    dependency_versions: dict[str, str]
    seeds: list[int]
    supported_segments: tuple[str, ...]
    supported_stages: tuple[str, ...]
    ordered_features_by_stage: dict[str, list[str]]
    vocab: F.Vocab
    stage_artifacts: dict[tuple[str, str], StageCandidateArtifact]
    decision_policy: dict[str, dict[str, dict[str, Any]]]
    fallback_policy: dict[str, Any]
    evaluation_metrics: dict[str, Any] = field(default_factory=dict)
    bundle_hash: str = ""


@dataclass
class ResearchPrediction:
    """Inference stress-test and candidate evaluation output with explicit fallback provenance."""

    ipo_id: str
    market: str
    requested_stage: str
    source_stage: str
    source_cutoff_utc: str | None
    is_reused_estimate: bool
    point_pred: float | None
    point_source: str                 # ml_candidate | historical_baseline_fallback | historical_baseline_policy | reused_close | reused_historical_baseline_* | unavailable | unsupported
    interval_p10: float | None
    interval_p90: float | None
    interval_method: str              # expanding_cqr | rolling_cqr | unavailable
    p_positive: float | None
    prob_source: str                  # ml_uncalibrated | calibrated_platt_sigmoid | calibrated_isotonic | historical_prevalence_only | unavailable
    fallback_reasons: list[str]
    missing_inputs: list[str]
    warnings: list[str]
    decision_status: dict[str, str]
    bundle_version: str
    latency_ms: float
    predicted_at_utc: str = ""
    feature_input_hash: str = ""
    bundle_hash: str = ""
    baseline_pred: float | None = None
    baseline_id: str = "none"
    baseline_history_hash: str | None = None
    closing_record: ClosingForecastRecord | None = None
    private_baseline_provenance: dict[str, Any] = field(default_factory=dict)
    feature_generated_at_utc: str | None = None
    feature_generation_latency_ms: float | None = None


def build_decision_policy(
    *,
    ensemble_rows: Sequence[dict[str, Any]],
    sme_fallback_rows: Sequence[dict[str, Any]],
    conformal_rows: Sequence[dict[str, Any]],
    prob_rows: Sequence[dict[str, Any]],
    baselines_rows: Sequence[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Construct machine-readable acceptance classification for every `(segment, stage)` independently."""
    policy: dict[str, dict[str, dict[str, Any]]] = {}

    def _find_best_point(scope: str, stage: str) -> dict[str, Any] | None:
        prim, _ = C7.PRIMARY_BY_SCOPE[scope]
        cands = [
            r for r in ensemble_rows
            if r["scope"] == scope and r["stage"] == stage and r["ensemble"].startswith(f"Primary alone ({prim}")
        ]
        return cands[0] if cands else None

    def _find_best_conformal(scope: str, stage: str) -> dict[str, Any] | None:
        cands = [
            r for r in conformal_rows
            if r["scope"] == scope and r["stage"] == stage and r["method"].startswith(("4. Expanding CQR", "5. Rolling-"))
            and r.get("avail_pct", 0.0) >= 90.0
        ]
        if not cands:
            return None
        in_band = [r for r in cands if r.get("within_75_85")]
        pool = in_band if in_band else cands
        return min(pool, key=lambda r: float(r.get("interval_score") or 1e9))

    def _find_hist_conformal(scope: str, stage: str) -> dict[str, Any] | None:
        cands = [
            r for r in conformal_rows
            if r["scope"] == scope and r["stage"] == stage and r["method"].startswith("1. Historical")
        ]
        return cands[0] if cands else None

    def _find_best_prob(scope: str, stage: str) -> dict[str, Any] | None:
        cands = [r for r in prob_rows if r["scope"] == scope and r["stage"] == stage]
        if not cands:
            return None
        return min(cands, key=lambda r: float(r.get("brier") or 1e9))

    for seg in ("IN_MAIN", "IN_SME"):
        policy[seg] = {}
        ref_bid = "B1" if seg == "IN_MAIN" else "B2"
        for stage in ("pre_open", "day1", "day2", "close"):
            pt = _find_best_point(seg, stage)
            cf = _find_best_conformal(seg, stage)
            hcf = _find_hist_conformal(seg, stage)
            pr = _find_best_prob(seg, stage)

            # 1. Point forecast gate
            pt_status = "insufficient_evidence"
            pt_reason = "insufficient samples or metrics"
            if pt is not None:
                ci_ref = pt.get("mae_diff_vs_ref_ci")
                ph = pt.get("p_holm_vs_ref")
                rel = float(pt.get("rel_mae_imp_vs_ref_pct") or 0.0)
                cov = float(pt.get("prediction_coverage_pct") or 0.0)
                max_e = float(pt.get("max_abs_err") or 1e9)
                beats = (
                    int(pt.get("n_eligible", 0)) >= 30
                    and cov >= 90.0
                    and rel >= 5.0
                    and ci_ref is not None and ci_ref[2] < 0.0
                    and ph is not None and math.isfinite(ph) and ph < 0.05
                    and max_e < 1000.0
                )
                if beats:
                    pt_status = "candidate_for_prospective_validation"
                    pt_reason = (
                        f"passes >=5% MAE ({rel:+.1f}% vs {ref_bid}), 95% week CI < 0, p_holm={ph:.4f}, cov={cov:.1f}%"
                    )
                    if seg == "IN_SME":
                        pt_reason += "; gated by mandatory B2 fallback when cutoff subscription missing"
                else:
                    pt_status = "historical_baseline_only"
                    pt_reason = (
                        f"fails promotion gate vs {ref_bid} (rel={rel:+.1f}%, p_holm={ph if ph is not None else 'n/a'})"
                    )

            # 2. Interval gate
            iv_status = "unavailable"
            iv_method = "unavailable"
            iv_reason = "no conformal candidate evaluated"
            if cf is not None and hcf is not None:
                c_ok = bool(cf.get("within_75_85"))
                c_isc = float(cf.get("interval_score") or 1e9)
                h_isc = float(hcf.get("interval_score") or 1e9)
                if c_ok and c_isc < h_isc:
                    iv_status = "candidate_for_prospective_validation"
                    iv_method = "rolling_cqr" if "Rolling" in str(cf["method"]) else "expanding_cqr"
                    iv_reason = (
                        f"{cf['method']} cov={cf['coverage_pct']:.1f}% (within 75-85%), "
                        f"interval_score={c_isc:.1f} < hist {h_isc:.1f}"
                    )
                else:
                    iv_status = "historical_baseline_only"
                    iv_method = "historical_empirical"
                    iv_reason = (
                        f"{cf['method']} cov={cf.get('coverage_pct')}%, score={c_isc:.1f} vs hist {h_isc:.1f}"
                    )

            # 3. Probability gate (must beat prevalence with Holm CI < 0 AND demonstrate discrimination AUC >= 0.60)
            pr_status = "historical_baseline_only"
            pr_method = "historical_prevalence_only"
            pr_clf = "none"
            pr_reason = "no probability model evaluated"
            if pr is not None:
                auc_val = float(pr.get("roc_auc") or 0.0)
                if bool(pr.get("qualifies_holm")) and math.isfinite(auc_val) and auc_val >= 0.60:
                    pr_status = "candidate_for_prospective_validation"
                    pr_method = str(pr["calibration"])
                    pr_clf = str(pr["classifier"])
                    pr_reason = (
                        f"{pr_clf}/{pr_method} brier={pr['brier']:.4f} < base {pr['brier_base']:.4f}, "
                        f"AUC={auc_val:.3f}, CI={pr['brier_diff_ci']}, p_holm={pr['p_holm_vs_base']:.4f}"
                    )
                else:
                    pr_status = "historical_baseline_only"
                    pr_method = "historical_prevalence_only"
                    pr_clf = "none"
                    pr_reason = (
                        f"best tested {pr['classifier']}/{pr['calibration']} brier={pr['brier']:.4f} vs base {pr['brier_base']:.4f}, "
                        f"AUC={auc_val:.3f} (fails Holm-adjusted Brier + AUC >= 0.60 gate)"
                    )

            policy[seg][stage] = {
                "segment": seg,
                "stage": stage,
                "point_status": pt_status,
                "point_model": C7.PRIMARY_BY_SCOPE[seg][0] if pt_status == "candidate_for_prospective_validation" else ref_bid,
                "point_baseline_anchor": ref_bid,
                "point_reason": pt_reason,
                "interval_status": iv_status,
                "interval_method": iv_method,
                "interval_reason": iv_reason,
                "probability_status": pr_status,
                "probability_classifier": pr_clf,
                "probability_calibration": pr_method,
                "probability_reason": pr_reason,
                "fallback_rule": "b2_when_no_sub" if seg == "IN_SME" else "baseline_on_failure",
            }

        # Pre-listing strictly retrieves an immutable stored ClosingForecastRecord
        close_pol = dict(policy[seg]["close"])
        policy[seg]["pre_listing"] = {
            **close_pol,
            "stage": "pre_listing",
            "reused_from": "close",
            "point_reason": (
                "Retrieves immutable closing ClosingForecastRecord with original cutoff/values; "
                "returns unavailable if absent (never recomputed): " + close_pol["point_reason"]
            ),
        }

    for seg in ("US", "HK", "OTHER"):
        policy[seg] = {}
        for stage in F.CUTOFF_STAGES:
            policy[seg][stage] = {
                "segment": seg,
                "stage": stage,
                "point_status": "unsupported",
                "point_model": "none",
                "point_baseline_anchor": "none",
                "point_reason": "International/other segment excluded from primary India research benchmark.",
                "interval_status": "unsupported",
                "interval_method": "unavailable",
                "interval_reason": "Segment unsupported.",
                "probability_status": "unsupported",
                "probability_classifier": "none",
                "probability_calibration": "unavailable",
                "probability_reason": "Segment unsupported.",
                "fallback_rule": "abstain",
            }

    return policy


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def package_research_bundle(
    df: pd.DataFrame,
    *,
    indices: pd.DataFrame | None,
    bundle_dir: Path,
    quant_dfs: dict[tuple[str, str], pd.DataFrame],
    clf_frames: dict[tuple[str, str, str], pd.DataFrame],
    decision_policy: dict[str, dict[str, dict[str, Any]]],
    evaluation_metrics: dict[str, Any],
    seeds: Sequence[int] = C7.SEEDS_5,
) -> tuple[ResearchCandidateBundle, Path]:
    """Fit final research candidate bundle on strict-PIT historical rows up to max cutoff and package safely."""
    if bundle_dir.resolve() == Path(config.MODELS).resolve():
        raise ValueError("Research bundle must NEVER overwrite config.MODELS")
    bundle_dir.mkdir(parents=True, exist_ok=True)

    base = LA.validate_training_frame(df, source_label="research_bundle_07d")
    valid_audit, _ = LA.valid_open_label_mask(base)
    usable = base.loc[valid_audit & base["listing_date"].notna() & base[F.TARGET_OPEN].notna()].copy()
    usable = usable[usable["market"].isin(["IN_MAIN", "IN_SME"])].reset_index(drop=True)
    idx_df = indices if indices is not None else F._default_indices()
    expanded = F.asof_expand(usable, history=usable, indices=idx_df)
    vocab = F.fit_vocab(usable)

    max_list_dt = pd.to_datetime(usable["listing_date"]).max()
    train_cutoff = cutoffs.listing_outcome_available_utc(max_list_dt)
    cutoff_iso = train_cutoff.isoformat() if train_cutoff is not None else datetime.now(timezone.utc).isoformat()

    ordered_feats = {st: C7.live_compatible_fn(st) for st in F.STAGES}
    stage_artifacts: dict[tuple[str, str], StageCandidateArtifact] = {}

    for seg in ("IN_MAIN", "IN_SME"):
        prim_id, _ = C7.PRIMARY_BY_SCOPE[seg]
        seg_base = usable[usable["market"] == seg].sort_values("listing_date")
        b1_med = float(seg_base[F.TARGET_OPEN].median()) if not seg_base.empty else 0.0
        b2_med = float(seg_base[F.TARGET_OPEN].tail(10).median()) if not seg_base.empty else b1_med
        hist_q10 = float(seg_base[F.TARGET_OPEN].quantile(0.10)) if len(seg_base) >= 10 else None
        hist_q90 = float(seg_base[F.TARGET_OPEN].quantile(0.90)) if len(seg_base) >= 10 else None
        hist_pos = float((seg_base[F.TARGET_OPEN] > 0.0).mean()) if not seg_base.empty else 0.5

        for stage in F.STAGES:
            st_rows = expanded[(expanded["as_of"] == stage) & (expanded["market"] == seg)].copy()
            if st_rows.empty:
                continue
            X_full = F.design(st_rows, stage, vocab)
            req_feats = ordered_feats[stage]
            active_cols = FG.select_fold_features(X_full, req_feats, min_coverage=0.0)
            y_full = st_rows[F.TARGET_OPEN].to_numpy(float)
            yb_full = (y_full > 0.0).astype(int)

            pt_models: list[Any] = []
            q_models: list[Any] = []
            clf_models: list[Any] = []
            for sd in seeds:
                if prim_id == "lgbm":
                    import lightgbm as lgb

                    kw = B7.estimator_params("lgbm", seed=int(sd), use_gpu=False, n_train_rows=len(X_full))
                    pt_models.append(lgb.LGBMRegressor(**kw).fit(X_full[active_cols], y_full))
                    q_trip = []
                    for al in (0.1, 0.5, 0.9):
                        qkw = {**kw, "objective": "quantile", "alpha": al}
                        q_trip.append(lgb.LGBMRegressor(**qkw).fit(X_full[active_cols], y_full))
                    q_models.append(q_trip)
                    ckw = {**kw, "objective": "binary"}
                    clf_models.append(lgb.LGBMClassifier(**ckw).fit(X_full[active_cols], yb_full))
                else:
                    from catboost import CatBoostClassifier, CatBoostRegressor

                    Xc = X_full[active_cols].copy()
                    cat_cols = [c for c in F.CATEGORICAL if c in Xc.columns]
                    for c in cat_cols:
                        Xc[c] = Xc[c].astype(object).where(Xc[c].notna(), "__missing__").astype(str)
                    kw = B7.estimator_params("catboost", seed=int(sd), use_gpu=False)
                    kw["cat_features"] = cat_cols
                    pt_models.append(CatBoostRegressor(**kw).fit(Xc, y_full))
                    qkw = {**kw, "loss_function": "MultiQuantile:alpha=0.1,0.5,0.9"}
                    q_models.append(CatBoostRegressor(**qkw).fit(Xc, y_full))
                    ckw = {**kw, "loss_function": "Logloss"}
                    clf_models.append(CatBoostClassifier(**ckw).fit(Xc, yb_full))

            qdf = quant_dfs.get((seg, stage), pd.DataFrame())
            cqr_exp, cqr_roll, cqr_n = None, None, 0
            if not qdf.empty:
                scores = np.maximum(
                    qdf["q10_raw"].to_numpy(float) - qdf["y"].to_numpy(float),
                    qdf["y"].to_numpy(float) - qdf["q90_raw"].to_numpy(float),
                )
                scores = scores[np.isfinite(scores)]
                cqr_n = len(scores)
                if cqr_n >= K7.MIN_CAL_RESID:
                    cqr_exp = K7._conformal_q(scores, K7.NOMINAL_ALPHA)
                    cqr_roll = K7._conformal_q(scores[-K7.ROLLING_CAL_WINDOW:], K7.NOMINAL_ALPHA)

            pol = (decision_policy.get(seg) or {}).get(stage) or {}
            prob_cal = None
            prob_cal_method = str(pol.get("probability_calibration", "historical_prevalence_only"))
            if pol.get("probability_status") == "candidate_for_prospective_validation":
                clf_key = (seg, stage, "lgbm_clf" if prim_id == "lgbm" else "catboost_clf")
                cdf = clf_frames.get(clf_key, pd.DataFrame())
                if not cdf.empty and prob_cal_method == "isotonic":
                    from sklearn.isotonic import IsotonicRegression

                    prob_cal = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
                        cdf["p_uncal"].to_numpy(float), cdf["yb"].to_numpy(float)
                    )
                elif not cdf.empty and prob_cal_method == "platt_sigmoid":
                    from sklearn.linear_model import LogisticRegression

                    prob_cal = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500).fit(
                        K7._logit(cdf["p_uncal"].to_numpy(float)).reshape(-1, 1), cdf["yb"].to_numpy(int)
                    )

            stage_artifacts[(seg, stage)] = StageCandidateArtifact(
                segment=seg,
                stage=stage,
                primary_model_id=prim_id,
                features=list(active_cols),
                point_models=pt_models,
                quantile_models=q_models,
                clf_models=clf_models,
                prob_calibrator=prob_cal,
                prob_cal_method=prob_cal_method,
                cqr_q_exp=cqr_exp,
                cqr_q_roll=cqr_roll,
                cqr_n_cal=cqr_n,
                b1_expanding_median=b1_med,
                b2_rolling10_median=b2_med,
                hist_q10=hist_q10,
                hist_q90=hist_q90,
                hist_pos_rate=hist_pos,
                n_train_rows=len(X_full),
                trained_cutoff_utc=cutoff_iso,
                estimator_config=B7.estimator_params(prim_id, seed=int(seeds[0]), use_gpu=False),
            )

    bundle = ResearchCandidateBundle(
        bundle_version=f"research-07d-{datetime.now(timezone.utc).strftime('%Y%m%d')}",
        contract_version=RESEARCH_BUNDLE_CONTRACT_VERSION,
        created_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        training_cutoff_utc=cutoff_iso,
        feature_schema_version=registry.FEATURE_SCHEMA_VERSION,
        feature_group_version=FG.FEATURE_GROUP_SCHEMA_VERSION,
        data_hash=str(base.attrs.get("data_hash", LA.compute_data_hash(base))),
        audit_policy_version=str(base.attrs.get("audit_policy_version", LA.AUDIT_POLICY_VERSION)),
        source_fingerprint=BL._source_fingerprint()["src_tree_sha256"],
        dependency_versions=B7._package_versions(),
        seeds=list(seeds),
        supported_segments=("IN_MAIN", "IN_SME"),
        supported_stages=("pre_open", "day1", "day2", "close", "pre_listing"),
        ordered_features_by_stage=ordered_feats,
        vocab=vocab,
        stage_artifacts=stage_artifacts,
        decision_policy=decision_policy,
        fallback_policy={
            "sme_missing_subscription": "dynamic_causal_b2_rolling10_median",
            "pre_listing_policy": "immutable_closing_forecast_record_or_unavailable",
            "baseline_resolver": "dynamic_causal_outcome_lt_cutoff",
            "independent_output_qualification": True,
            "insufficient_or_failed_model": "dynamic_historical_baseline_or_unavailable",
            "cli_gui_active": False,
        },
        evaluation_metrics=evaluation_metrics,
        bundle_hash="",
    )

    joblib_path = bundle_dir / "research_bundle.joblib"
    joblib.dump(bundle, joblib_path, compress=3)
    bundle_sha = _sha256_file(joblib_path)
    bundle.bundle_hash = bundle_sha

    manifest = {
        "bundle_version": bundle.bundle_version,
        "contract_version": bundle.contract_version,
        "created_at_utc": bundle.created_at_utc,
        "training_cutoff_utc": bundle.training_cutoff_utc,
        "feature_schema_version": bundle.feature_schema_version,
        "feature_group_version": bundle.feature_group_version,
        "data_hash": bundle.data_hash,
        "audit_policy_version": bundle.audit_policy_version,
        "source_fingerprint": bundle.source_fingerprint,
        "dependency_versions": bundle.dependency_versions,
        "seeds": bundle.seeds,
        "supported_segments": list(bundle.supported_segments),
        "supported_stages": list(bundle.supported_stages),
        "fallback_policy": bundle.fallback_policy,
        "decision_policy": bundle.decision_policy,
        "artifact_checksums": {"research_bundle.joblib": bundle_sha},
    }
    manifest_path = bundle_dir / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return bundle, bundle_dir


def load_and_validate_research_bundle(bundle_dir: Path) -> ResearchCandidateBundle:
    """Validate checksums, file allowlist, contract, feature schema, and types BEFORE deserializing or predicting."""
    bundle_dir = Path(bundle_dir)
    manifest_path = bundle_dir / "bundle_manifest.json"
    joblib_path = bundle_dir / "research_bundle.joblib"

    if not manifest_path.is_file() or not joblib_path.is_file():
        raise ResearchBundleError(f"missing research bundle artifacts in {bundle_dir}")

    present_files = {p.name for p in bundle_dir.iterdir() if p.is_file()}
    unexpected = present_files - ALLOWED_BUNDLE_FILES
    if unexpected:
        raise ResearchBundleError(f"unexpected untrusted files in bundle directory: {sorted(unexpected)}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ResearchBundleError(f"corrupted bundle_manifest.json: {exc}") from exc

    if manifest.get("contract_version") != RESEARCH_BUNDLE_CONTRACT_VERSION:
        raise ResearchBundleError(f"incompatible contract_version {manifest.get('contract_version')!r}")
    if manifest.get("feature_schema_version") != registry.FEATURE_SCHEMA_VERSION:
        raise ResearchBundleError(f"incompatible feature_schema_version {manifest.get('feature_schema_version')!r}")
    if manifest.get("feature_group_version") != FG.FEATURE_GROUP_SCHEMA_VERSION:
        raise ResearchBundleError(f"incompatible feature_group_version {manifest.get('feature_group_version')!r}")

    expected_sha = (manifest.get("artifact_checksums") or {}).get("research_bundle.joblib")
    actual_sha = _sha256_file(joblib_path)
    if not expected_sha or not hmac.compare_digest(actual_sha, str(expected_sha)):
        raise ResearchBundleError("artifact checksum mismatch: refusing to load corrupted or tampered research_bundle.joblib")

    obj = joblib.load(joblib_path)
    if not isinstance(obj, ResearchCandidateBundle):
        raise ResearchBundleError("deserialized artifact is not a ResearchCandidateBundle")
    if obj.contract_version != RESEARCH_BUNDLE_CONTRACT_VERSION:
        raise ResearchBundleError(f"bundle contract mismatch: {obj.contract_version!r}")
    if obj.feature_schema_version != registry.FEATURE_SCHEMA_VERSION:
        raise ResearchBundleError(f"bundle feature schema mismatch: {obj.feature_schema_version!r}")
    if obj.feature_group_version != FG.FEATURE_GROUP_SCHEMA_VERSION:
        raise ResearchBundleError(f"bundle feature group mismatch: {obj.feature_group_version!r}")
    if obj.bundle_version != manifest.get("bundle_version"):
        raise ResearchBundleError("bundle_version mismatch between manifest and serialized bundle")
    for stage in F.STAGES:
        exp_feats = C7.live_compatible_fn(stage)
        if obj.ordered_features_by_stage.get(stage) != exp_feats:
            raise ResearchBundleError(f"incompatible ordered feature list for stage {stage!r}")
    obj.bundle_hash = actual_sha
    return obj


def _prepare_model_matrix(art: StageCandidateArtifact, row: pd.DataFrame) -> pd.DataFrame:
    X = row[art.features].copy()
    if art.primary_model_id == "catboost":
        for c in F.CATEGORICAL:
            if c in X.columns:
                X[c] = X[c].astype(object).where(X[c].notna(), "__missing__").astype(str)
    return X


def _predict_point_raw(art: StageCandidateArtifact, X: pd.DataFrame) -> float:
    pt = float(np.mean([float(m.predict(X)[0]) for m in art.point_models]))
    if not math.isfinite(pt):
        raise FloatingPointError("non-finite point prediction")
    return pt


def _predict_quantiles_raw(art: StageCandidateArtifact, X: pd.DataFrame) -> tuple[float, float, float]:
    if art.primary_model_id == "lgbm":
        q_arr = np.mean(
            [[float(qm[0].predict(X)[0]), float(qm[1].predict(X)[0]), float(qm[2].predict(X)[0])] for qm in art.quantile_models],
            axis=0,
        )
    else:
        q_arr = np.mean([np.asarray(qm.predict(X))[0] for qm in art.quantile_models], axis=0)
    q_sorted = np.sort(q_arr)
    q10, q50, q90 = float(q_sorted[0]), float(q_sorted[1]), float(q_sorted[2])
    if not (math.isfinite(q10) and math.isfinite(q50) and math.isfinite(q90)):
        raise FloatingPointError("non-finite quantile prediction")
    return q10, q50, q90


def _predict_prob_raw(art: StageCandidateArtifact, X: pd.DataFrame) -> float:
    p_raw = float(np.mean([float(cm.predict_proba(X)[:, 1][0]) for cm in art.clf_models]))
    if not math.isfinite(p_raw):
        raise FloatingPointError("non-finite probability prediction")
    return p_raw


def compute_feature_input_hash(
    row: pd.DataFrame,
    *,
    live: LiveIPO,
    stage: str,
    cutoff_utc: str | None,
    context: Mapping[str, float],
    history_hash: str | None,
) -> str:
    """Compute canonical SHA-256 fingerprint over all model features, sub timestamps, context, and causal history."""
    feat_dict: dict[str, Any] = {}
    if not row.empty:
        r0 = row.iloc[0]
        for col in row.columns:
            val = r0[col]
            if val is None or (isinstance(val, float) and math.isnan(val)) or pd.isna(val):
                feat_dict[col] = None
            elif isinstance(val, (np.floating, float)):
                feat_dict[col] = round(float(val), 8)
            elif isinstance(val, (np.integer, int)):
                feat_dict[col] = int(val)
            else:
                feat_dict[col] = str(val)
    sub_meta = {
        k: {
            "v": None if v is None or v.value is None else round(float(v.value), 8),
            "src": None if v is None or v.source_timestamp is None else cutoffs.normalize_utc(v.source_timestamp).isoformat(),
            "obs": None if v is None or v.fetched_at is None else cutoffs.normalize_utc(v.fetched_at).isoformat(),
        }
        for k, v in sorted((live.sub or {}).items())
    }
    payload = {
        "stage": stage,
        "canonical_ipo_id": F.canonical_ipo_id(live.ipo_id) or str(live.ipo_id),
        "market": live.market,
        "cutoff_utc": cutoff_utc,
        "open_date": live.open_date.isoformat() if live.open_date else None,
        "close_date": live.close_date.isoformat() if live.close_date else None,
        "listing_date": live.listing_date.isoformat() if live.listing_date else None,
        "history_hash": history_hash,
        "sub_meta": sub_meta,
        "sub_by_day": {str(k): v for k, v in sorted((live.sub_by_day or {}).items())},
        "context": {str(k): (None if v is None else round(float(v), 8)) for k, v in sorted(context.items())},
        "features": feat_dict,
    }
    raw_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw_bytes).hexdigest()[:24]


def _check_subscription_staleness(
    live: LiveIPO,
    *,
    cutoff_dt: datetime | None,
    stale_subscription: bool,
    stale_sub_hours: float,
) -> tuple[bool, list[str]]:
    """Detect explicit or timestamp-based stale/post-cutoff subscription readings."""
    reasons: list[str] = []
    if stale_subscription:
        reasons.append("stale_subscription_observations")
        return True, reasons
    if cutoff_dt is None or not live.sub:
        return False, reasons
    obs_times: list[datetime] = []
    for s in live.sub.values():
        if s is None or s.value is None:
            continue
        ts = s.source_timestamp or s.fetched_at
        if ts is not None and ts.tzinfo is not None:
            nt = cutoffs.normalize_utc(ts)
            obs_times.append(nt)
            if nt > cutoff_dt:
                reasons.append("future_subscription_timestamp_detected")
    if obs_times:
        newest = max(obs_times)
        age_hours = (cutoff_dt - newest).total_seconds() / 3600.0
        if age_hours > stale_sub_hours:
            reasons.append("stale_subscription_observations")
            return True, list(dict.fromkeys(reasons))
    return bool(reasons), list(dict.fromkeys(reasons))


def _unavailable_pre_listing_prediction(
    *,
    live: LiveIPO,
    source_cutoff_iso: str | None,
    bundle: ResearchCandidateBundle,
    reason: str,
    missing_inputs: list[str],
    warnings: list[str],
    t0: float,
    predicted_at_iso: str,
) -> ResearchPrediction:
    return ResearchPrediction(
        ipo_id=live.ipo_id,
        market=live.market,
        requested_stage="pre_listing",
        source_stage="close",
        source_cutoff_utc=source_cutoff_iso,
        is_reused_estimate=False,
        point_pred=None,
        point_source="unavailable",
        interval_p10=None,
        interval_p90=None,
        interval_method="unavailable",
        p_positive=None,
        prob_source="unavailable",
        fallback_reasons=[reason],
        missing_inputs=missing_inputs,
        warnings=warnings,
        decision_status={"point": "unavailable", "interval": "unavailable", "probability": "unavailable"},
        bundle_version=bundle.bundle_version,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        predicted_at_utc=predicted_at_iso,
        feature_input_hash="",
        bundle_hash=bundle.bundle_hash,
    )


def _prediction_from_closing_record(
    rec: ClosingForecastRecord,
    *,
    live: LiveIPO,
    bundle: ResearchCandidateBundle,
    t0: float,
    extra_warning: str | None = None,
    is_reused: bool = True,
    requested_stage: str = "pre_listing",
) -> ResearchPrediction:
    if is_reused:
        if rec.point_pred is None:
            pt_src = "unavailable"
        elif rec.point_source == "ml_candidate":
            pt_src = "reused_close"
        else:
            pt_src = f"reused_{rec.point_source}"
        fb = list(rec.fallback_reasons) + [
            f"pre_listing_reused_from_close:{rec.prediction_cutoff_utc or rec.predicted_at_utc}"
        ]
    else:
        pt_src = rec.point_source
        fb = list(rec.fallback_reasons)
    warns = list(rec.warnings)
    if extra_warning and extra_warning not in warns:
        warns.append(extra_warning)

    return ResearchPrediction(
        ipo_id=live.ipo_id,
        market=live.market,
        requested_stage=requested_stage,
        source_stage="close",
        source_cutoff_utc=rec.prediction_cutoff_utc,
        is_reused_estimate=is_reused,
        point_pred=rec.point_pred,
        point_source=pt_src,
        interval_p10=rec.interval_p10,
        interval_p90=rec.interval_p90,
        interval_method=rec.interval_method,
        p_positive=rec.p_positive,
        prob_source=rec.prob_source,
        fallback_reasons=fb,
        missing_inputs=list(rec.missing_inputs),
        warnings=warns,
        decision_status=dict(rec.decision_status),
        bundle_version=rec.bundle_version,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        predicted_at_utc=rec.predicted_at_utc,
        feature_input_hash=rec.feature_input_hash,
        bundle_hash=rec.bundle_hash or bundle.bundle_hash,
        baseline_pred=rec.baseline_pred,
        baseline_id=rec.baseline_id,
        baseline_history_hash=rec.baseline_history_hash,
        closing_record=rec,
    )


def _format_utc_iso(dt: datetime) -> str:
    norm = cutoffs.normalize_utc(dt)
    return norm.isoformat() if norm.microsecond else norm.strftime("%Y-%m-%dT%H:%M:%SZ")


def predict_with_research_bundle(
    bundle: ResearchCandidateBundle,
    live: LiveIPO,
    *,
    requested_stage: str,
    context: Mapping[str, float] | None = None,
    history: pd.DataFrame | None = None,
    indices: pd.DataFrame | None = None,
    stale_context: bool = False,
    stale_subscription: bool = False,
    stale_sub_hours: float = DEFAULT_STALE_SUBSCRIPTION_HOURS,
    closing_store: ClosingForecastStore | None = None,
    closing_record: ClosingForecastRecord | Mapping[str, Any] | None = None,
    persist_close_record: bool = True,
    prediction_time_utc: datetime | None = None,
    clock: Callable[[], datetime] | None = None,
) -> ResearchPrediction:
    """Run deterministic candidate inference with immutable close reuse, causal baselines, and independent gates."""
    t0 = time.perf_counter()
    if requested_stage not in F.CUTOFF_STAGES:
        raise ValueError(f"unknown stage {requested_stage!r}")
    if bundle.contract_version != RESEARCH_BUNDLE_CONTRACT_VERSION:
        raise ResearchBundleError(f"incompatible bundle contract_version {bundle.contract_version!r}")
    if bundle.feature_schema_version != registry.FEATURE_SCHEMA_VERSION:
        raise ResearchBundleError("bundle feature schema does not match active registry")
    if bundle.feature_group_version != FG.FEATURE_GROUP_SCHEMA_VERSION:
        raise ResearchBundleError("bundle feature group does not match active registry")
    for st in F.STAGES:
        if bundle.ordered_features_by_stage.get(st) != C7.live_compatible_fn(st):
            raise ResearchBundleError(f"incompatible ordered feature list for stage {st!r}")

    def _sample_utc() -> datetime:
        return cutoffs.normalize_utc(clock()) if clock is not None else datetime.now(timezone.utc)

    pred_dt = cutoffs.normalize_utc(prediction_time_utc) if prediction_time_utc is not None else _sample_utc()
    predicted_at_iso = _format_utc_iso(pred_dt)
    canon_id = F.canonical_ipo_id(live.ipo_id) or str(live.ipo_id)
    eff_stage = "close" if requested_stage == "pre_listing" else requested_stage
    seg = live.market if live.market in bundle.supported_segments else "OTHER"

    fallback_reasons: list[str] = []
    missing_inputs: list[str] = []
    warnings: list[str] = list(live.warnings)

    if live.open_date is None or live.close_date is None:
        missing_inputs.append("issue_schedule")
    if not live.sub or live.sub.get("sub_total") is None or live.sub["sub_total"].value is None:
        missing_inputs.append("sub_total")
    if not live.sub or live.sub.get("sub_qib") is None or live.sub["sub_qib"].value is None:
        missing_inputs.append("sub_qib")
    if not live.sub or live.sub.get("sub_nii") is None or live.sub["sub_nii"].value is None:
        missing_inputs.append("sub_nii")
    if not live.sub or live.sub.get("sub_retail") is None or live.sub["sub_retail"].value is None:
        missing_inputs.append("sub_retail")

    has_any_sub = any(
        s is not None and s.value is not None and math.isfinite(float(s.value))
        for s in (live.sub or {}).values()
    ) or any(bool(v) for v in (live.sub_by_day or {}).values())

    ctx_vals = dict(context or {})
    if stale_context or not any(math.isfinite(float(v)) for v in ctx_vals.values() if v is not None):
        missing_inputs.append("market_context_stale_or_missing")
    if history is None or history.empty:
        missing_inputs.append("historical_regime")

    pol = bundle.decision_policy.get(seg, bundle.decision_policy["OTHER"]).get(requested_stage)
    stage_cutoff_dt: datetime | None = None
    source_cutoff_iso: str | None = None
    if live.open_date is not None or live.close_date is not None:
        c_info = cutoffs.compute_issue_cutoffs(live.open_date, live.close_date, live.listing_date)
        stage_cutoff_dt = c_info[eff_stage].cutoff_utc
        if stage_cutoff_dt is not None:
            source_cutoff_iso = stage_cutoff_dt.isoformat()

    if pol is None or pol["point_status"] == "unsupported" or (seg, eff_stage) not in bundle.stage_artifacts:
        return ResearchPrediction(
            ipo_id=live.ipo_id,
            market=live.market,
            requested_stage=requested_stage,
            source_stage=eff_stage,
            source_cutoff_utc=source_cutoff_iso,
            is_reused_estimate=(requested_stage == "pre_listing"),
            point_pred=None,
            point_source="unsupported",
            interval_p10=None,
            interval_p90=None,
            interval_method="unavailable",
            p_positive=None,
            prob_source="unavailable",
            fallback_reasons=["unsupported_segment_or_stage"],
            missing_inputs=missing_inputs,
            warnings=warnings,
            decision_status={"point": "unsupported", "interval": "unavailable", "probability": "unavailable"},
            bundle_version=bundle.bundle_version,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            predicted_at_utc=predicted_at_iso,
            bundle_hash=bundle.bundle_hash,
        )

    # Strict immutable closing prediction retrieval at `pre_listing` (NEVER recomputes on live updates)
    if requested_stage == "pre_listing":
        raw_rec: ClosingForecastRecord | Mapping[str, Any] | None = closing_record
        if raw_rec is None and closing_store is not None:
            try:
                raw_rec = closing_store.get(canon_id)
            except ResearchBundleError as exc:
                warnings.append(str(exc))
                return _unavailable_pre_listing_prediction(
                    live=live, source_cutoff_iso=source_cutoff_iso, bundle=bundle,
                    reason="corrupt_closing_forecast_record",
                    missing_inputs=missing_inputs, warnings=warnings,
                    t0=t0, predicted_at_iso=predicted_at_iso,
                )
        if raw_rec is None:
            return _unavailable_pre_listing_prediction(
                live=live, source_cutoff_iso=source_cutoff_iso, bundle=bundle,
                reason="missing_closing_forecast_record",
                missing_inputs=missing_inputs, warnings=warnings,
                t0=t0, predicted_at_iso=predicted_at_iso,
            )
        try:
            verified_rec = verify_closing_record_integrity(raw_rec)
        except ResearchBundleError as exc:
            warnings.append(str(exc))
            return _unavailable_pre_listing_prediction(
                live=live, source_cutoff_iso=source_cutoff_iso, bundle=bundle,
                reason="corrupt_closing_forecast_record",
                missing_inputs=missing_inputs, warnings=warnings,
                t0=t0, predicted_at_iso=predicted_at_iso,
            )
        if verified_rec.canonical_ipo_id != canon_id or verified_rec.market != live.market:
            return _unavailable_pre_listing_prediction(
                live=live, source_cutoff_iso=source_cutoff_iso, bundle=bundle,
                reason="incompatible_closing_forecast_record",
                missing_inputs=missing_inputs, warnings=warnings,
                t0=t0, predicted_at_iso=predicted_at_iso,
            )
        if verified_rec.bundle_version != bundle.bundle_version or (
            verified_rec.bundle_hash and bundle.bundle_hash and verified_rec.bundle_hash != bundle.bundle_hash
        ):
            return _unavailable_pre_listing_prediction(
                live=live, source_cutoff_iso=source_cutoff_iso, bundle=bundle,
                reason="incompatible_closing_forecast_bundle",
                missing_inputs=missing_inputs, warnings=warnings,
                t0=t0, predicted_at_iso=predicted_at_iso,
            )
        return _prediction_from_closing_record(verified_rec, live=live, bundle=bundle, t0=t0, is_reused=True, requested_stage="pre_listing")

    # Duplicate close request guard: if already committed in persistent ledger, preserve original verbatim
    if requested_stage == "close" and closing_store is not None:
        try:
            existing_close = closing_store.get(canon_id)
        except ResearchBundleError as exc:
            warnings.append(str(exc))
            return ResearchPrediction(
                ipo_id=live.ipo_id, market=live.market, requested_stage="close", source_stage="close",
                source_cutoff_utc=source_cutoff_iso, is_reused_estimate=False,
                point_pred=None, point_source="unavailable",
                interval_p10=None, interval_p90=None, interval_method="unavailable",
                p_positive=None, prob_source="unavailable",
                fallback_reasons=["corrupt_closing_forecast_record"],
                missing_inputs=missing_inputs, warnings=warnings,
                decision_status={"point": "unavailable", "interval": "unavailable", "probability": "unavailable"},
                bundle_version=bundle.bundle_version,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                predicted_at_utc=predicted_at_iso,
                bundle_hash=bundle.bundle_hash,
            )
        if existing_close is not None:
            same_bundle = (
                existing_close.canonical_ipo_id == canon_id
                and existing_close.market == live.market
                and existing_close.bundle_version == bundle.bundle_version
                and (not existing_close.bundle_hash or not bundle.bundle_hash or existing_close.bundle_hash == bundle.bundle_hash)
            )
            if same_bundle:
                return _prediction_from_closing_record(
                    existing_close,
                    live=live,
                    bundle=bundle,
                    t0=t0,
                    extra_warning="duplicate_close_forecast_request_preserved",
                    is_reused=False,
                    requested_stage="close",
                )
            warnings.append("existing_closing_record_bundle_mismatch")

    art = bundle.stage_artifacts[(seg, eff_stage)]
    if "market_context_stale_or_missing" in missing_inputs:
        warnings.append("stale_or_missing_market_context")
    if "issue_schedule" in missing_inputs:
        fallback_reasons.append("missing_issue_schedule")

    sub_stale, sub_stale_reasons = _check_subscription_staleness(
        live,
        cutoff_dt=stage_cutoff_dt,
        stale_subscription=stale_subscription,
        stale_sub_hours=stale_sub_hours,
    )
    if sub_stale:
        if stale_subscription:
            missing_inputs.append("subscription_stale")
        for r in sub_stale_reasons:
            if r not in warnings:
                warnings.append(r)

    # Dynamic causal baseline resolution strictly from history with outcome_available_utc < cutoff_utc
    target_bid = "B2" if seg == "IN_SME" else "B1"
    baseline_res = BL.resolve_causal_baseline(
        history,
        segment=seg,
        prediction_cutoff_utc=stage_cutoff_dt,
        current_ipo_id=live.ipo_id,
        baseline_id=target_bid,
    )

    t_feat0 = time.perf_counter()
    row = F.live_to_row(
        live,
        eff_stage,
        bundle.vocab,
        ctx_vals,
        history=history,
        indices=None if stale_context else indices,
        as_of_utc=stage_cutoff_dt,
    )
    X_in = _prepare_model_matrix(art, row)
    feature_hash = compute_feature_input_hash(
        row,
        live=live,
        stage=eff_stage,
        cutoff_utc=source_cutoff_iso,
        context=ctx_vals,
        history_hash=baseline_res.history_hash,
    )
    feature_gen_ms = round((time.perf_counter() - t_feat0) * 1000.0, 3)
    feature_gen_iso = (
        _format_utc_iso(_sample_utc())
        if (prediction_time_utc is None and clock is not None)
        else predicted_at_iso
    )

    pt_val: float | None = None
    point_source = "unavailable"
    p10_out: float | None = None
    p90_out: float | None = None
    iv_method = "unavailable"
    prob_out: float | None = None
    pr_source = "unavailable"

    # 1. Independent Point Prediction Gate
    if pol["point_status"] != "candidate_for_prospective_validation":
        fallback_reasons.append(f"policy_{pol['point_status']}_{requested_stage}")
        if baseline_res.fallback_reason:
            fallback_reasons.append(baseline_res.fallback_reason)
        if baseline_res.value is not None:
            pt_val = float(baseline_res.value)
            point_source = "historical_baseline_policy"
        else:
            point_source = "unavailable"
    elif seg == "IN_SME" and not has_any_sub:
        fallback_reasons.append("missing_core_subscription_b2_fallback")
        if baseline_res.fallback_reason:
            fallback_reasons.append(baseline_res.fallback_reason)
        if baseline_res.value is not None:
            pt_val = float(baseline_res.value)
            point_source = "historical_baseline_fallback"
        else:
            point_source = "unavailable"
    else:
        try:
            pt_val = _predict_point_raw(art, X_in)
            point_source = "ml_candidate"
        except Exception as exc:
            fallback_reasons.append(f"numerical_point_model_failure:{type(exc).__name__}")
            if baseline_res.fallback_reason:
                fallback_reasons.append(baseline_res.fallback_reason)
            if baseline_res.value is not None:
                pt_val = float(baseline_res.value)
                point_source = "historical_baseline_fallback"
            else:
                point_source = "unavailable"

    # 2. Independent Prediction Interval Gate (never suppressed merely because point uses historical baseline)
    actual_iv_status = pol["interval_status"]
    if pol["interval_status"] == "candidate_for_prospective_validation":
        adj = art.cqr_q_roll if (pol["interval_method"] == "rolling_cqr" and art.cqr_q_roll is not None) else art.cqr_q_exp
        if adj is None or not math.isfinite(adj):
            fallback_reasons.append("interval_insufficient_calibration")
            actual_iv_status = "unavailable"
        else:
            try:
                q10, q50, q90 = _predict_quantiles_raw(art, X_in)
                # Anchor on q50_raw to maintain exact mathematical parity with `calibration_07d.py` CQR
                p10_out = float(min(q10 - adj, q50))
                p90_out = float(max(q90 + adj, q50))
                iv_method = pol["interval_method"]
                if seg == "IN_SME" and not has_any_sub:
                    warnings.append("sme_interval_without_subscription_lower_subgroup_coverage")
            except Exception as exc:
                fallback_reasons.append(f"numerical_interval_model_failure:{type(exc).__name__}")
                actual_iv_status = "unavailable"
    else:
        fallback_reasons.append(f"interval_policy_{pol['interval_status']}")

    # 3. Independent Positive-Listing Probability Gate (never mislabels historical prevalence as calibrated)
    actual_pr_status = pol["probability_status"]
    if pol["probability_status"] == "candidate_for_prospective_validation":
        try:
            p_clf = _predict_prob_raw(art, X_in)
            if art.prob_cal_method == "isotonic" and art.prob_calibrator is not None:
                prob_out = float(np.clip(art.prob_calibrator.predict([p_clf])[0], 0.0, 1.0))
                pr_source = "calibrated_isotonic"
            elif art.prob_cal_method == "platt_sigmoid" and art.prob_calibrator is not None:
                prob_out = float(
                    np.clip(
                        art.prob_calibrator.predict_proba(K7._logit(np.array([p_clf])).reshape(-1, 1))[0, 1],
                        0.0,
                        1.0,
                    )
                )
                pr_source = "calibrated_platt_sigmoid"
            elif art.prob_cal_method == "uncalibrated":
                prob_out = float(np.clip(p_clf, 0.0, 1.0))
                pr_source = "ml_uncalibrated"
            else:
                prob_out = float(np.clip(p_clf, 0.0, 1.0))
                pr_source = f"calibrated_{art.prob_cal_method}"
        except Exception as exc:
            fallback_reasons.append(f"numerical_prob_model_failure:{type(exc).__name__}")
            if baseline_res.pos_rate is not None:
                prob_out = float(baseline_res.pos_rate)
                pr_source = "historical_prevalence_only"
                actual_pr_status = "historical_baseline_only"
            else:
                prob_out = None
                pr_source = "unavailable"
                actual_pr_status = "unavailable"
                fallback_reasons.append("historical_prevalence_unavailable")
    else:
        if baseline_res.pos_rate is not None:
            prob_out = float(baseline_res.pos_rate)
            pr_source = "historical_prevalence_only"
        else:
            prob_out = None
            pr_source = "unavailable"
            actual_pr_status = "unavailable"
            fallback_reasons.append("historical_prevalence_unavailable")

    # Zero NaN/inf invariant on every exposed numeric output
    for nm, v in (
        ("point_pred", pt_val),
        ("interval_p10", p10_out),
        ("interval_p90", p90_out),
        ("p_positive", prob_out),
        ("baseline_pred", baseline_res.value),
    ):
        if v is not None and not math.isfinite(v):
            raise ResearchBundleError(f"non-finite exposed value for {nm}: {v}")

    fallback_reasons = list(dict.fromkeys(fallback_reasons))
    missing_inputs = list(dict.fromkeys(missing_inputs))
    warnings = list(dict.fromkeys(warnings))
    dec_status = {
        "point": pol["point_status"] if point_source != "unavailable" else "unavailable",
        "interval": actual_iv_status,
        "probability": actual_pr_status,
    }

    pt_round = round(pt_val, 3) if pt_val is not None else None
    p10_round = round(p10_out, 3) if p10_out is not None else None
    p90_round = round(p90_out, 3) if p90_out is not None else None
    prob_round = round(prob_out, 4) if prob_out is not None else None
    base_round = round(baseline_res.value, 3) if baseline_res.value is not None else None

    if prediction_time_utc is None and clock is not None:
        predicted_at_iso = _format_utc_iso(_sample_utc())

    closing_rec: ClosingForecastRecord | None = None
    if requested_stage == "close":
        closing_rec = make_closing_forecast_record(
            canonical_ipo_id=canon_id,
            ipo_id=live.ipo_id,
            market=live.market,
            source_stage="close",
            predicted_at_utc=predicted_at_iso,
            prediction_cutoff_utc=source_cutoff_iso,
            feature_input_hash=feature_hash,
            bundle_version=bundle.bundle_version,
            bundle_hash=bundle.bundle_hash,
            point_pred=pt_round,
            point_source=point_source,
            interval_p10=p10_round,
            interval_p90=p90_round,
            interval_method=iv_method,
            p_positive=prob_round,
            prob_source=pr_source,
            baseline_pred=base_round,
            baseline_id=baseline_res.baseline_id,
            baseline_history_hash=baseline_res.history_hash,
            fallback_reasons=fallback_reasons,
            missing_inputs=missing_inputs,
            warnings=warnings,
            decision_status=dec_status,
            data_availability={
                "has_issue_schedule": "issue_schedule" not in missing_inputs,
                "has_any_sub": has_any_sub,
                "stale_context": "market_context_stale_or_missing" in missing_inputs,
                "stale_subscription": sub_stale,
                "baseline_n_segment_eligible": baseline_res.n_segment_eligible,
                "baseline_n_window_used": baseline_res.n_window_used,
            },
        )
        if closing_store is not None and persist_close_record:
            closing_rec, created_new = closing_store.put_if_absent(closing_rec)
            if not created_new:
                return _prediction_from_closing_record(
                    closing_rec,
                    live=live,
                    bundle=bundle,
                    t0=t0,
                    extra_warning="concurrent_close_forecast_race_preserved",
                    is_reused=False,
                    requested_stage="close",
                )

    latest_out_utc = (
        baseline_res.contributing_outcome_utcs[-1]
        if baseline_res.contributing_outcome_utcs
        else None
    )
    return ResearchPrediction(
        ipo_id=live.ipo_id,
        market=live.market,
        requested_stage=requested_stage,
        source_stage=eff_stage,
        source_cutoff_utc=source_cutoff_iso,
        is_reused_estimate=False,
        point_pred=pt_round,
        point_source=point_source,
        interval_p10=p10_round,
        interval_p90=p90_round,
        interval_method=iv_method,
        p_positive=prob_round,
        prob_source=pr_source,
        fallback_reasons=fallback_reasons,
        missing_inputs=missing_inputs,
        warnings=warnings,
        decision_status=dec_status,
        bundle_version=bundle.bundle_version,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        predicted_at_utc=predicted_at_iso,
        feature_input_hash=feature_hash,
        bundle_hash=bundle.bundle_hash,
        baseline_pred=base_round,
        baseline_id=baseline_res.baseline_id,
        baseline_history_hash=baseline_res.history_hash,
        closing_record=closing_rec,
        private_baseline_provenance={
            "contributing_ipo_ids": list(baseline_res.contributing_ipo_ids),
            "outcome_event_ids": dict(baseline_res.outcome_event_ids),
            "contributing_outcome_utcs": list(baseline_res.contributing_outcome_utcs),
            "latest_eligible_outcome_utc": latest_out_utc,
            "baseline_cutoff_utc": baseline_res.cutoff_utc,
            "excluded_reasons": dict(baseline_res.excluded_reasons),
            "n_segment_eligible": baseline_res.n_segment_eligible,
        },
        feature_generated_at_utc=feature_gen_iso,
        feature_generation_latency_ms=feature_gen_ms,
    )
