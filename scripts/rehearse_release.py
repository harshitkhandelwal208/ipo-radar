"""Export reviewed source, build and smoke a wheel; never publish or read private data.

Run with the repository venv: python scripts/rehearse_release.py --output <new-dir>
Dependencies are installed from pip before the offline smoke checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv
import zipfile

ROOT = Path(__file__).resolve().parents[1]
# Deliberately no broad docs/tests/scripts glob: historical reports and fixtures
# have not been cleared for redistribution. New files require explicit review.
ROOT_FILES = (
    "pyproject.toml", "LICENSE", "LICENSE-DATA", "NOTICE.md",
    "CHANGELOG.md", "CONTRIBUTING.md", "SECURITY.md", "CODE_OF_CONDUCT.md",
    ".github/ISSUE_TEMPLATE/bug_report.yml", ".github/ISSUE_TEMPLATE/feature_request.yml",
    ".github/pull_request_template.md",
    "docs/MODEL_CARD.md", "docs/ARCHITECTURE.md", "docs/RELEASE_CHECKLIST.md",
    "docs/RELEASE_REHEARSAL.md", "docs/RELEASE_NOTES.md",
    "docs/LICENSING_MATRIX.md", "docs/BEGINNER_ISSUES.md",
    "scripts/rehearse_release.py", ".github/workflows/clean-wheel.yml",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args: list[str], cwd: Path, env: dict[str, str]) -> str:
    result = subprocess.run(args, cwd=cwd, env=env, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"Command failed: {args}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New private rehearsal directory outside the repository")
    args = parser.parse_args()
    out = args.output.resolve()
    if out == ROOT or ROOT in out.parents:
        parser.error("output must be outside the repository")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    source = out / "source"
    source.mkdir()
    paths = sorted([p for p in ROOT_FILES if (ROOT / p).is_file()] + [p.relative_to(ROOT).as_posix() for p in (ROOT / "src/ipo_radar").rglob("*.py")])
    for rel in paths:
        original = ROOT / rel
        if original.is_symlink():
            raise RuntimeError(f"Refusing symlink: {rel}")
        target = source / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
    # The release notes are the public source landing page; the development
    # README contains historical claims outside this export.
    if (source / "docs/RELEASE_NOTES.md").is_file():
        shutil.copyfile(source / "docs/RELEASE_NOTES.md", source / "README.md")
        paths = sorted(paths + ["README.md"])
    manifest = {rel: sha(source / rel) for rel in paths}
    (out / "source-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("IPO_", "PYTHONPATH", "PYTHONHOME"))}
    source_zip = out / "source-export.zip"
    with zipfile.ZipFile(source_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for rel in paths:
            archive.write(source / rel, rel)
        archive.write(out / "source-manifest.json", "source-manifest.json")
    build_source = out / "build-source"
    shutil.copytree(source, build_source)
    wheel_dir = out / "wheels"
    run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "--wheel-dir", str(wheel_dir), str(build_source)], out, env)
    wheel, = wheel_dir.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        members = archive.namelist()
        for name in members:
            p = Path(name)
            allowed_source = name.startswith("ipo_radar/") and name.endswith(".py")
            allowed_meta = p.parts[0].startswith("ipo_radar-") and p.parts[0].endswith(".dist-info")
            if p.is_absolute() or ".." in p.parts or not (allowed_source or allowed_meta):
                raise RuntimeError(f"Unexpected wheel member: {name}")
    smoke = out / "smoke"
    smoke.mkdir()
    venv_dir = out / "venv"
    venv.EnvBuilder(with_pip=True).create(venv_dir)
    bin_dir = venv_dir / ("Scripts" if os.name == "nt" else "bin")
    python = bin_dir / ("python.exe" if os.name == "nt" else "python")
    run([str(python), "-m", "pip", "install", str(wheel)], smoke, env)
    home = out / "home"
    home.mkdir()
    env.update(HOME=str(home), USERPROFILE=str(home), IPO_RADAR_CONFIG=str(home / "config"), XDG_CONFIG_HOME=str(home / "xdg-config"), XDG_CACHE_HOME=str(home / "xdg-cache"), HTTP_PROXY="http://127.0.0.1:9", HTTPS_PROXY="http://127.0.0.1:9", ALL_PROXY="http://127.0.0.1:9", NO_PROXY="", PIP_NO_INDEX="1")
    env.update(http_proxy=env["HTTP_PROXY"], https_proxy=env["HTTPS_PROXY"], all_proxy=env["ALL_PROXY"], no_proxy="")
    # Socket guard makes the synthetic checks fail on any attempted network call.
    (smoke / "sitecustomize.py").write_text("import socket\ndef blocked(*a, **k):\n    raise RuntimeError('offline smoke forbids network')\nsocket.socket.connect = blocked\nsocket.socket.connect_ex = blocked\nsocket.socket.sendto = blocked\nsocket.create_connection = blocked\nsocket.getaddrinfo = blocked\n", encoding="utf-8")
    env["PYTHONPATH"] = str(smoke)
    demo = run([str(bin_dir / ("ipo.exe" if os.name == "nt" else "ipo")), "research", "demo", "--json"], smoke, env)
    payload = json.loads(demo)
    for key in ("synthetic_demo_only", "closing_committed", "pre_listing_reused_from_prediction_id", "integrity_verified"):
        if payload.get(key) is not True:
            raise RuntimeError(f"Synthetic demo failed required outcome: {key}")
    if payload.get("coverage", {}).get("aggregate_only") is not True:
        raise RuntimeError("Synthetic demo did not preserve aggregate-only reporting")
    (out / "demo.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    toy = """import json, pathlib, ipo_radar
import numpy as np
from sklearn.linear_model import Ridge
assert 'site-packages' in str(pathlib.Path(ipo_radar.__file__))
x = np.arange(60, dtype=float).reshape(30, 2)
y = 0.25 * x[:, 0] - 2
model = Ridge(alpha=1).fit(x[:24], y[:24])
pred = model.predict(x[24:])
assert np.isfinite(pred).all() and np.mean((pred-y[24:])**2) < 0.01
print(json.dumps({'kind': 'synthetic_toy_training', 'train_rows': 24, 'held_out_rows': 6, 'mse': float(np.mean((pred-y[24:])**2)), 'saved_weights': False}))
"""
    (out / "toy-training.json").write_text(run([str(python), "-c", toy], smoke, env), encoding="utf-8")
    result = {"status": "pass", "source_file_count": len(paths), "wheel": wheel.name, "wheel_sha256": sha(wheel), "manifest_sha256": sha(out / "source-manifest.json"), "source_export_sha256": sha(source_zip), "wheel_members": members, "checks": ["explicit source allowlist", "wheel content allowlist", "fresh venv install", "isolated offline synthetic CLI demo", "synthetic toy training, no weights saved"]}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
