"""Task 09A.7 — Dataset manifest serialization, protected-artifact verification, and atomic checksum checks."""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ipo_radar import config
from ipo_radar.data.exchange_native.contracts import (
    CODE_VERSION,
    DATASET_VARIANTS,
    DATASET_VERSION,
    DIAGNOSTIC_COLUMNS,
    LABEL_COLUMNS,
    PROHIBITED_FEATURE_TOKENS,
    SCHEMA_VERSION,
    DatasetManifest,
    canonical_json,
    deterministic_content_hash,
)
from ipo_radar.data.label_audit import sha256_file

REQUIRED_RUN_FILES: tuple[str, ...] = (
    "dataset.parquet",
    "features.parquet",
    "labels.parquet",
    "eligibility.parquet",
    "quarantine.parquet",
    "feature_registry.json",
    "provenance.json",
    "split_manifest.json",
    "coverage.json",
    "quality_report.json",
    "leakage_report.json",
    "training_readiness.json",
    "dataset_manifest.json",
)


def protected_artifact_hashes(*, config_dir: Path | None = None) -> dict[str, str | None]:
    """Capture SHA-256 digests of the 4 protected artifacts without modifying anything."""
    cfg_dir = Path(config_dir) if config_dir is not None else config.CONFIG_DIR
    targets = {
        "models/bundle.joblib": config.MODELS / "bundle.joblib",
        "data/processed/ipos.audited-v2.parquet": config.IPOS_PARQUET,
        "research_bundle.joblib": cfg_dir / "experiments" / "task07d" / "research_bundle" / "research_bundle.joblib",
        "bundle_manifest.json": cfg_dir / "experiments" / "task07d" / "research_bundle" / "bundle_manifest.json",
    }
    out: dict[str, str | None] = {}
    for label, path in targets.items():
        out[label] = sha256_file(path) if path.is_file() else None
    return out


def compute_table_content_digest(df: pd.DataFrame) -> str:
    """Compute a deterministic hash over sorted dataframe rows/columns independent of parquet metadata bytes."""
    if df.empty:
        return deterministic_content_hash({"columns": list(df.columns), "rows": []})
    cols = list(df.columns)
    records = df[cols].to_dict(orient="records")
    return deterministic_content_hash({"columns": cols, "rows": records})


def validate_output_destination(target_dir: Path, *, config_dir: Path | None = None) -> Path:
    """Ensure candidate artifacts never overwrite repository protected paths or public git trees."""
    resolved = Path(target_dir).resolve()
    forbidden = (
        config.MODELS.resolve(),
        config.PROCESSED.resolve(),
        (Path(config_dir or config.CONFIG_DIR) / "experiments" / "task07d").resolve(),
    )
    for guard in forbidden:
        if resolved == guard or guard in resolved.parents:
            raise ValueError(f"Refusing to write Task 09A candidate artifacts inside protected path: {resolved}")
    return resolved


def write_private_json(path: Path, payload: Any) -> str:
    """Write canonical JSON with 0600 permissions and return SHA-256."""
    text = json.dumps(payload, indent=2, sort_keys=True, default=str, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_dataset_manifest(
    *,
    dataset_variant: str,
    config_fingerprint: str,
    content_hash: str,
    built_at_utc: str | None,
    data_availability_cutoff_utc: str | None,
    source_fingerprints: Mapping[str, str],
    input_row_counts: Mapping[str, int],
    output_row_counts: Mapping[str, int],
    feature_order: Sequence[str],
    evidence_class_counts: Mapping[str, int],
    artifact_checksums: Mapping[str, str],
    training_readiness_by_variant: Mapping[str, str],
    protected_artifacts_modified: bool = False,
) -> DatasetManifest:
    """Construct immutable DatasetManifest preserving separation between content hash and run timestamp."""
    if dataset_variant not in DATASET_VARIANTS and dataset_variant != "ALL_VARIANTS":
        raise ValueError(f"Invalid dataset_variant: {dataset_variant!r}")
    return DatasetManifest(
        schema_version=SCHEMA_VERSION,
        dataset_version=DATASET_VERSION,
        dataset_variant=dataset_variant,
        code_version=CODE_VERSION,
        config_fingerprint=config_fingerprint,
        content_hash=content_hash,
        built_at_utc=built_at_utc or datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        data_availability_cutoff_utc=data_availability_cutoff_utc,
        source_fingerprints=dict(source_fingerprints),
        input_row_counts={str(k): int(v) for k, v in input_row_counts.items()},
        output_row_counts={str(k): int(v) for k, v in output_row_counts.items()},
        feature_order=tuple(feature_order),
        evidence_class_counts={str(k): int(v) for k, v in evidence_class_counts.items()},
        artifact_checksums=dict(artifact_checksums),
        training_readiness_by_variant=dict(training_readiness_by_variant),
        protected_artifacts_modified=bool(protected_artifacts_modified),
        promotion_decision="none",
    )


def verify_run_artifacts(run_dir: Path) -> dict[str, Any]:
    """Verify every required file, manifest contract, SHA-256 checksum, and feature-layer isolation."""
    run_path = Path(run_dir)
    issues: list[str] = []
    if not run_path.is_dir():
        return {
            "exists": False,
            "verified": False,
            "read_only": True,
            "network_calls": 0,
            "issues": ["run_dir_missing"],
            "manifest": None,
        }

    for fname in REQUIRED_RUN_FILES:
        if not (run_path / fname).is_file():
            issues.append(f"missing_artifact:{fname}")

    manifest_path = run_path / "dataset_manifest.json"
    manifest: dict[str, Any] | None = None
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                issues.append("corrupted_manifest_not_object")
                manifest = None
        except Exception as exc:
            issues.append(f"corrupted_manifest_json:{type(exc).__name__}")
            manifest = None

    if manifest is not None:
        if manifest.get("schema_version") != SCHEMA_VERSION:
            issues.append(f"incompatible_schema_version:{manifest.get('schema_version')}")
        if manifest.get("dataset_version") != DATASET_VERSION:
            issues.append(f"invalid_dataset_version:{manifest.get('dataset_version')}")
        checksums = manifest.get("artifact_checksums")
        if not isinstance(checksums, dict) or not checksums:
            issues.append("missing_artifact_checksums")
        else:
            for fname, expected_sha in checksums.items():
                fpath = run_path / fname
                if not fpath.is_file():
                    issues.append(f"checksum_target_missing:{fname}")
                    continue
                actual_sha = sha256_file(fpath)
                if actual_sha != expected_sha:
                    issues.append(f"checksum_mismatch:{fname}")

        feat_path = run_path / "features.parquet"
        if feat_path.is_file():
            try:
                fdf = pd.read_parquet(feat_path)
                expected_order = list(manifest.get("feature_order") or [])
                feature_cols = [c for c in fdf.columns if c not in ("canonical_ipo_id", "window", "cutoff_utc")]
                for col in feature_cols:
                    low = col.lower()
                    if col in LABEL_COLUMNS or col in DIAGNOSTIC_COLUMNS:
                        issues.append(f"layer_violation_in_features:{col}")
                    elif any(tok in low for tok in PROHIBITED_FEATURE_TOKENS):
                        issues.append(f"prohibited_token_in_features:{col}")
                if expected_order and feature_cols != expected_order:
                    issues.append("feature_order_mismatch")
            except Exception as exc:
                issues.append(f"unreadable_features_parquet:{type(exc).__name__}")

    return {
        "exists": True,
        "verified": len(issues) == 0,
        "read_only": True,
        "network_calls": 0,
        "run_dir": str(run_path),
        "issues": issues,
        "manifest": manifest,
    }


def read_run_manifest(run_dir: Path) -> dict[str, Any]:
    """Read manifest strictly offline without mutating files."""
    manifest_path = Path(run_dir) / "dataset_manifest.json"
    if not manifest_path.is_file():
        return {"exists": False, "read_only": True, "network_calls": 0, "manifest": None}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"exists": True, "read_only": True, "network_calls": 0, "manifest": data}
