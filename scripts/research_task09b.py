#!/usr/bin/env python3
"""Offline CPU research only. No model persistence or protected input writes."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, hashlib, importlib, json, platform, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge, ElasticNet, LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier, RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, balanced_accuracy_score, matthews_corrcoef, recall_score, brier_score_loss
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

def metrics(d):
    y = d.y.to_numpy()
    z = (y < 0).astype(int)
    p = d.p.to_numpy()
    yh = d.pred.to_numpy()
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum((np.mean(bins == b) * abs(np.mean(z[bins == b]) - np.mean(p[bins == b])) for b in np.unique(bins)))
    return dict(n=len(d), mae=mean_absolute_error(y, yh), rmse=float(np.sqrt(mean_squared_error(y, yh))), balanced_accuracy=balanced_accuracy_score(z, p >= 0.5), mcc=matthews_corrcoef(z, p >= 0.5), loss_recall=recall_score(z, p >= 0.5, zero_division=0), brier=brier_score_loss(z, p), loss_prevalence=float(z.mean()), mean_loss_probability=float(p.mean()), ece_10=ece)

def main():
    a = argparse.ArgumentParser()
    a.add_argument('--run', type=Path, default=Path.home() / '.config/ipo-radar/experiments/task09a/runs/exchange-native-v1-a_structural_baseline-e3fd1f7b1594')
    a.add_argument('--output', type=Path, required=True)
    args = a.parse_args()
    t = time.monotonic()
    out = args.output
    out.mkdir(parents=True, exist_ok=False, mode=448)
    files = sorted(args.run.iterdir())
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}
    assert hashes['dataset_manifest.json'] == '4a3f8dcfa6c74f0d8f1d777ac685c441fecd520a5c15869102354ab4667f3f44', 'Only the reviewed original 09A run supports positional mapping'
    manifest = json.loads((args.run / 'dataset_manifest.json').read_text())
    assert all((hashes[name] == value for name, value in manifest['artifact_checksums'].items()))
    d = pd.read_parquet(args.run / 'dataset.parquet')
    l = pd.read_parquet(args.run / 'labels.parquet')
    f = pd.read_parquet(args.run / 'features.parquet')
    e = pd.read_parquet(args.run / 'eligibility.parquet')
    assert len(d) == len(l) == len(f) == len(e)
    for c in ('cutoff_utc', 'window', 'list_open_gain_pct', 'open_label_status'):
        assert d[c].equals(l[c]), c
    assert d.canonical_ipo_id.equals(f.canonical_ipo_id) and d.canonical_ipo_id.equals(e.canonical_ipo_id)
    assert d.canonical_ipo_id.is_unique
    d['available'] = pd.to_datetime(l.outcome_available_utc, utc=True)
    d['cutoff'] = pd.to_datetime(d.cutoff_utc, utc=True)
    d['year'] = d.cutoff.dt.year
    registry = json.loads((args.run / 'feature_registry.json').read_text())['feature_order']
    assert len(registry) == 14
    market = [c for c in registry if c.startswith('idx_') or c == 'vix_level']
    size = ['issue_size_m', 'lot_size']
    fresh = ['fresh_issue_pct', 'ofs_pct']
    bands = ['price_low', 'price_high', 'price_midpoint', 'price_band_width_pct']
    ablations = {'market': market, 'size_lot': size, 'combined': market + size, 'fresh_ofs': market + size + fresh, 'bands': registry, 'bands_missing': registry}
    packages = {}
    optional = {}
    for pkg, rc, cc, kw in [('lightgbm', 'LGBMRegressor', 'LGBMClassifier', dict(n_estimators=40, num_leaves=7, verbosity=-1, n_jobs=1)), ('catboost', 'CatBoostRegressor', 'CatBoostClassifier', dict(iterations=40, depth=3, verbose=False, thread_count=1, allow_writing_files=False)), ('xgboost', 'XGBRegressor', 'XGBClassifier', dict(n_estimators=40, max_depth=3, n_jobs=1, tree_method='hist'))]:
        try:
            m = importlib.import_module(pkg)
            packages[pkg] = m.__version__
            optional[pkg] = (getattr(m, rc), getattr(m, cc), kw)
        except ImportError:
            packages[pkg] = 'unavailable'

    def models():
        result = {'ridge_logistic': (Ridge(alpha=10), LogisticRegression(C=0.1, max_iter=1000)), 'elastic_logistic': (ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=3000), LogisticRegression(C=0.1, penalty='l1', solver='liblinear', random_state=9)), 'extra_trees': (ExtraTreesRegressor(n_estimators=40, min_samples_leaf=8, n_jobs=1, random_state=9), ExtraTreesClassifier(n_estimators=40, min_samples_leaf=8, n_jobs=1, random_state=9)), 'random_forest': (RandomForestRegressor(n_estimators=40, min_samples_leaf=8, n_jobs=1, random_state=9), RandomForestClassifier(n_estimators=40, min_samples_leaf=8, n_jobs=1, random_state=9)), 'hist_gradient': (HistGradientBoostingRegressor(max_iter=40, max_leaf_nodes=7, early_stopping=False, random_state=9), HistGradientBoostingClassifier(max_iter=40, max_leaf_nodes=7, early_stopping=False, random_state=9))}
        for k, (r, c, kw) in optional.items():
            result[k] = (r(**kw), c(**kw))
        return result
    eligible = d[d.eligible].set_index('canonical_ipo_id', drop=False)
    assert len(eligible) == manifest['output_row_counts']['eligible_unique_ipos']
    assert d.eligible.equals(e.eligible)
    assert not eligible.list_open_gain_pct.isna().any()
    folds = json.loads((args.run / 'split_manifest.json').read_text())['folds']
    seen = set()
    rows = []
    audit = []
    for fold in folds:
        tr = eligible.loc[fold['train_ids']]
        te = eligible.loc[fold['test_ids']]
        cut = pd.Timestamp(fold['fold_cutoff_utc'])
        assert set(tr.index).isdisjoint(te.index)
        assert not seen.intersection(te.index)
        seen.update(te.index)
        keep = (tr.available < cut) & (tr.cutoff < cut)
        audit.append(dict(fold=fold['fold_id'], manifest_train=len(tr), causal_train=int(keep.sum()), test=len(te), removed=int((~keep).sum())))
        tr = tr[keep]
        assert len(tr) >= 30 and te.cutoff.min() >= cut
        y = tr.list_open_gain_pct.to_numpy()
        z = (y < 0).astype(int)
        assert len(np.unique(z)) == 2

        def add(name, ab, pred, p):
            for j, (_, r) in enumerate(te.iterrows()):
                rows.append(dict(id=r.canonical_ipo_id, fold=fold['fold_id'], year=int(r.year), market=r.market, model=name, ablation=ab, y=r.list_open_gain_pct, pred=float(pred[j]), p=float(np.clip(p[j], 0, 1))))
        for name, train in [('historical', tr), ('rolling100', tr.sort_values('available').tail(100))]:
            add(name, 'none', np.repeat(train.list_open_gain_pct.median(), len(te)), np.repeat((train.list_open_gain_pct < 0).mean(), len(te)))
        for ab, cols in ablations.items():
            prep = make_pipeline(SimpleImputer(strategy='median', add_indicator=ab.endswith('missing'), keep_empty_features=True), StandardScaler())
            x = prep.fit_transform(tr[cols])
            xt = prep.transform(te[cols])
            for name, (reg, clf) in models().items():
                reg.fit(x, y)
                clf.fit(x, z)
                add(name, ab, reg.predict(xt), clf.predict_proba(xt)[:, 1])
        print(f"{fold['fold_id']}: train={len(tr)} test={len(te)}", flush=True)
    pred = pd.DataFrame(rows)
    assert not pred.duplicated(['id', 'model', 'ablation']).any()
    pred.to_csv(out / 'predictions.csv', index=False)
    scores = []
    fold_scores = [dict(model=k[0], ablation=k[1], fold=k[2], **metrics(g)) for k, g in pred.groupby(['model', 'ablation', 'fold'])]
    pd.DataFrame(fold_scores).to_csv(out / 'fold_metrics.csv', index=False)
    calibration = pred.assign(probability_bin=np.minimum((pred.p * 10).astype(int), 9), loss=(pred.y < 0).astype(int)).groupby(['model', 'ablation', 'market', 'probability_bin']).agg(n=('p', 'size'), mean_probability=('p', 'mean'), observed_loss=('loss', 'mean'))
    calibration.to_csv(out / 'calibration.csv')
    for (name, ab), g in pred.groupby(['model', 'ablation']):
        for segment, h in [('pooled', g), *list(g.groupby('market'))]:
            scores.append(dict(model=name, ablation=ab, segment=segment, **metrics(h)))
    pd.DataFrame(scores).to_csv(out / 'metrics.csv', index=False)
    rng = np.random.default_rng(9)
    base = pred[pred.model == 'historical'].set_index('id')
    unc = []
    for (name, ab), g in pred.groupby(['model', 'ablation']):
        g = g.copy()
        b = base.loc[g.id]
        g['dmae'] = np.abs(g.y - g.pred).to_numpy() - np.abs(b.y - b.pred).to_numpy()
        g['dbrier'] = ((g.y < 0) - g.p) ** 2 - (((b.y < 0) - b.p) ** 2).to_numpy()
        years = g.year.unique()
        for metric in ('dmae', 'dbrier'):
            stats = g.groupby('year')[metric].agg(['sum', 'count'])
            vals = []
            for _ in range(1000):
                s = stats.loc[rng.choice(years, len(years), replace=True)]
                vals.append(s['sum'].sum() / s['count'].sum())
            unc.append(dict(model=name, ablation=ab, metric=metric, delta=g[metric].mean(), lo=np.quantile(vals, 0.025), hi=np.quantile(vals, 0.975), year_clusters=len(years)))
    pd.DataFrame(unc).to_csv(out / 'paired_uncertainty.csv', index=False)
    d.groupby(['market', 'eligible'], dropna=False).agg(n=('market', 'size'), median_gain=('list_open_gain_pct', 'median'), negative=('list_open_gain_pct', lambda x: int((x < 0).sum())), labels=('list_open_gain_pct', 'count'), median_issue_size=('issue_size_m', 'median')).to_csv(out / 'selection.csv')
    d.groupby(['year', 'eligible'], dropna=False).size().to_csv(out / 'selection_year.csv')
    d[registry].isna().groupby(d.eligible).mean().to_csv(out / 'missingness.csv')
    meta = dict(input=str(args.run), input_hashes=hashes, feature_order=registry, packages=packages, python=platform.python_version(), fold_audit=audit, eligible=len(eligible), unique_oos=len(seen), elapsed_s=time.monotonic() - t, promotion='none', label_id_overlap=int(d.canonical_ipo_id.isin(l.canonical_ipo_id).sum()), label_mapping='verified co-materialization row alignment: cutoff/window/target/status; canonical IDs from dataset/features/eligibility', seed=9)
    assert hashes == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}
    (out / 'manifest.json').write_text(json.dumps(meta, indent=2))
    for artifact in out.iterdir():
        artifact.chmod(384)
    print(json.dumps(meta, default=str))
if __name__ == '__main__':
    main()
