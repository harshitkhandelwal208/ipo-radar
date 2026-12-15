#!/usr/bin/env python3
"""Private final research fit; never registers or promotes a production model."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PIN_09A = '4a3f8dcfa6c74f0d8f1d777ac685c441fecd520a5c15869102354ab4667f3f44'
PIN_09B = {'manifest.json': '39c552c1d20f54bc3e5e02c781619817cd84e90fcab3183b4d0571d38740cf92',
           'metrics.csv': 'bd9333575b4300e1c4872ceecf74d34b0d690935b7dde46678f9cd273796e43d'}
FEATURES = ['issue_size_m', 'lot_size']


def hashes(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.iterdir()) if p.is_file()}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def predictions(bundle, frame):
    result = []
    for market, state in bundle.items():
        part = frame[frame.market == market]
        x = part[FEATURES]
        p = state['classifier'].predict_proba(x)
        loss_column = list(state['classifier'].classes_).index(1)
        for i, ident in enumerate(part.canonical_ipo_id):
            result.append({'id': ident, 'market': market,
                           'rolling100_gain_pct': state['rolling100_gain_pct'],
                           'rolling100_loss_probability': state['rolling100_loss_probability'],
                           'historical_loss_prevalence': state['historical_loss_prevalence'],
                           'challenger_gain_pct': float(state['regressor'].predict(x.iloc[[i]])[0]),
                           'challenger_loss_probability': float(p[i, loss_column])})
    return pd.DataFrame(result).sort_values('id').reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path.home() / '.config/ipo-radar/experiments/task09a/runs/exchange-native-v1-a_structural_baseline-e3fd1f7b1594')
    parser.add_argument('--evidence', type=Path, default=Path('/tmp/task09b-final'))
    parser.add_argument('--as-of', required=True, help='Explicit timezone-aware UTC decision timestamp')
    parser.add_argument('--output', required=True, type=Path, help='New versioned directory outside the repository')
    args = parser.parse_args()
    start = time.monotonic()
    os.umask(0o077)
    asof = pd.Timestamp(args.as_of)
    require(asof.tzinfo is not None, '--as-of must include a timezone')
    asof = asof.tz_convert('UTC')
    require(asof <= pd.Timestamp.now(tz='UTC'), '--as-of cannot be in the future')
    repo = Path(__file__).resolve().parents[1]
    out = args.output.resolve()
    require(not out.is_relative_to(repo), 'Outputs must remain outside git')
    require(not out.exists(), 'Output already exists; overwrites are forbidden')
    source_hashes, evidence_hashes = hashes(args.run), hashes(args.evidence)
    require(source_hashes['dataset_manifest.json'] == PIN_09A, 'Unreviewed 09A manifest')
    require(all(evidence_hashes.get(k) == v for k, v in PIN_09B.items()), 'Unreviewed 09B evidence')
    manifest = json.loads((args.run / 'dataset_manifest.json').read_text())
    evidence = json.loads((args.evidence / 'manifest.json').read_text())
    require(all(source_hashes.get(k) == v for k, v in manifest['artifact_checksums'].items()), '09A checksum mismatch')
    require(source_hashes == evidence['input_hashes'], '09B input hashes differ')
    require(evidence['promotion'] == 'none', 'Unexpected 09B decision')
    d, labels, features, eligibility = [pd.read_parquet(args.run / name) for name in
                                       ('dataset.parquet', 'labels.parquet', 'features.parquet', 'eligibility.parquet')]
    require(len(d) == len(labels) == len(features) == len(eligibility), 'Row alignment mismatch')
    for col in ('cutoff_utc', 'window', 'list_open_gain_pct', 'open_label_status'):
        require(d[col].equals(labels[col]), f'Label alignment failed: {col}')
    for other in (features, eligibility):
        require(d.canonical_ipo_id.equals(other.canonical_ipo_id), 'Canonical ID alignment failed')
    require(d.canonical_ipo_id.notna().all() and d.canonical_ipo_id.is_unique, 'Invalid canonical IDs')
    require(d.eligible.equals(eligibility.eligible), 'Eligibility mismatch')
    d['available'] = pd.to_datetime(labels.outcome_available_utc, utc=True, errors='raise')
    d['cutoff'] = pd.to_datetime(d.cutoff_utc, utc=True, errors='raise')
    eligible = d[d.eligible].copy()
    require(len(eligible) == manifest['output_row_counts']['eligible_unique_ipos'], 'Population mismatch')
    require(eligible.open_label_status.eq('valid_nonzero').all(), 'Invalid label status')
    require(np.isfinite(eligible.list_open_gain_pct).all(), 'Invalid targets')
    require(eligible.available.notna().all() and eligible.cutoff.notna().all(), 'Missing causal timestamps')
    require((eligible.available >= eligible.cutoff).all(), 'Outcome precedes decision cutoff')
    train = eligible[(eligible.available < asof) & (eligible.cutoff < asof)].copy()
    require(set(train.market) == {'IN_MAIN', 'IN_SME'}, 'Both segments required')
    bundle, summary = {}, {}
    for market, part in train.groupby('market'):
        part = part.sort_values(['available', 'canonical_ipo_id'], kind='stable')
        require(len(part) >= 100, 'At least 100 causal events per segment required')
        y = part.list_open_gain_pct.to_numpy()
        z = (y < 0).astype(int)
        require(len(np.unique(z)) == 2, 'Both loss classes required')
        recent = part.tail(100)
        reg = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(), ExtraTreesRegressor(n_estimators=40, min_samples_leaf=8, n_jobs=1, random_state=9))
        clf = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(), ExtraTreesClassifier(n_estimators=40, min_samples_leaf=8, n_jobs=1, random_state=9))
        reg.fit(part[FEATURES], y)
        clf.fit(part[FEATURES], z)
        state = dict(regressor=reg, classifier=clf, rolling100_gain_pct=float(recent.list_open_gain_pct.median()), rolling100_loss_probability=float((recent.list_open_gain_pct < 0).mean()), historical_loss_prevalence=float(z.mean()))
        bundle[market] = state
        summary[market] = {k: v for k, v in state.items() if k not in ('regressor', 'classifier')}
        summary[market].update(n=len(part), loss_count=int(z.sum()), latest_outcome_available=str(part.available.max()))
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    joblib.dump(bundle, out / 'research_bundle.joblib')
    before = predictions(bundle, train)
    after = predictions(joblib.load(out / 'research_bundle.joblib'), train)
    pd.testing.assert_frame_equal(before, after, check_exact=True)
    before.to_csv(out / 'reload_probe_predictions.csv', index=False)
    train[['canonical_ipo_id', 'market', 'cutoff', 'available']].to_csv(out / 'training_membership.csv', index=False)
    require(source_hashes == hashes(args.run), 'Inputs changed during fit')
    require(evidence_hashes == hashes(args.evidence), 'Evidence changed during fit')
    meta = dict(schema_version=1, purpose='final private research fit only', as_of_utc=str(asof), promotion='none', production_ready=False,
                source=str(args.run.resolve()), evidence=str(args.evidence.resolve()), input_hashes=source_hashes, evidence_hashes=evidence_hashes,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), feature_order=FEATURES, seed=9, cpu_threads=1,
                python=platform.python_version(), packages={k: v for k, v in [('numpy', np.__version__), ('pandas', pd.__version__), ('scikit-learn', sklearn.__version__), ('joblib', joblib.__version__)]},
                eligible_events=len(eligible), causal_training_events=len(train), excluded_by_as_of=len(eligible)-len(train), segments=summary,
                reload_prediction_parity='exact on every training event; diagnostic only, not evaluation', reload_probe_events=len(before),
                label_mapping='Pinned original co-materialization row order; cutoff/window/target/status checked; canonical IDs verified against features/eligibility. Legacy label IDs are not joined.',
                limitations=['No prospective evaluation or promotion', 'Archival feature publication timestamps unverified', 'Selection bias and absent historical zero outcomes persist', 'Challenger chosen exploratorily from 09B; no demonstrated incremental value'],
                output_hashes=hashes(out), elapsed_seconds=time.monotonic()-start)
    (out / 'manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
    for path in out.iterdir():
        path.chmod(0o600)
    print(json.dumps({'output': str(out), 'elapsed_seconds': meta['elapsed_seconds'], 'segments': summary, 'reload_prediction_parity': 'exact', 'promotion': 'none'}, indent=2))


if __name__ == '__main__':
    main()
