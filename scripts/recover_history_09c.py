#!/usr/bin/env python3
"""Offline conservative archival recovery; private proposals only, no availability inference."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import pandas as pd
from ipo_radar.live.chittorgarh import parse_detail

FIELDS = ('open_date', 'close_date', 'lot_size', 'price_low', 'price_high', 'issue_size_m', 'fresh_issue_pct')

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def clean(v):
    if v is None or pd.isna(v):
        return None
    return v.isoformat()[:10] if hasattr(v, 'isoformat') else v

def key(r):
    # No fuzzy aliases or legal suffix deletion: event date and market are mandatory.
    return (re.sub(r'[^a-z0-9]+', ' ', str(r.get('company', '')).lower()).strip(), r.get('market'), clean(r.get('listing_date')))

def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--output', required=True, type=Path)
    a.add_argument('--config', type=Path, default=Path.home()/'.config/ipo-radar')
    args = a.parse_args()
    if args.output.resolve().is_relative_to(Path.cwd().resolve()):
        raise ValueError('Row-level outputs must be outside the repository')
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    inputs = {}
    def track(p):
        inputs[str(p)] = digest(p)
        return p
    audited = pd.read_parquet(track(Path('data/processed/ipos.audited-v2.parquet')))
    india = audited[audited.market.isin(['IN_MAIN','IN_SME'])].copy()
    evidence = defaultdict(list)
    inventory = []
    def add(r, path, locator):
        k = key(r)
        if k[0] and k[1] in ('IN_MAIN','IN_SME') and k[2]:
            evidence[k].append((r, str(path), locator))
    # Existing independent source rows and historical backups may corroborate, never overwrite.
    for i,r in india.iterrows():
        add(r.to_dict(), Path('data/processed/ipos.audited-v2.parquet'), str(i))
    for p in sorted((args.config/'backups').glob('ipos*.parquet')):
        d = pd.read_parquet(track(p))
        for i,r in d.iterrows():
            add(r.to_dict(), p, str(i))
        inventory.append(dict(path=str(p), rows=len(d), kind='pre_audit_backup_not_independent'))
    for p in sorted(Path('data/raw/chittorgarh').glob('*.html')):
        track(p)
        try:
            x = parse_detail(p.read_text())
            r = {f:getattr(x,f,None) for f in (*FIELDS,'company','market','listing_date','issue_price')}
            add(r,p,'detail')
            inventory.append(dict(path=str(p),kind='publisher_html',parsed=True,listing_date=clean(x.listing_date)))
        except Exception as exc:
            inventory.append(dict(path=str(p),kind='publisher_html',parsed=False,error=type(exc).__name__))
    # Bid snapshots have no historical issue terms; inventory without inventing dates.
    for p in sorted(Path('data/raw/nse').glob('*.json')):
        obj = json.loads(track(p).read_text())
        inventory.append(dict(path=str(p),kind='nse_json',rows=len(obj.get('data',[])) if isinstance(obj,dict) else len(obj),recoverable_issue_terms=False))
    proposals, conflicts, queue = [], [], []
    matched = 0
    raw_matched = 0
    for i,row in india.iterrows():
        r = row.to_dict()
        peers = [(s,p,l) for s,p,l in evidence[key(r)] if not (p=='data/processed/ipos.audited-v2.parquet' and l==str(i))]
        if peers: matched += 1
        if any(p.startswith("data/raw/") for _,p,_ in peers): raw_matched += 1
        for f in FIELDS:
            observations = [(clean(s.get(f)),p,l) for s,p,l in peers if clean(s.get(f)) is not None]
            vals = {str(v) for v,_,_ in observations}
            current = clean(r.get(f))
            if current is not None and vals and vals != {str(current)}:
                conflicts.append(dict(ipo_id=r['ipo_id'],field=f,current=current,evidence=observations,reason='existing_value_disagreement'))
            if current is not None or not vals:
                continue
            # Require every peer with a known price to agree; reject conflicting issue terms.
            price = clean(r.get('issue_price'))
            price_conflict = any(clean(s.get('issue_price')) is not None and price is not None and abs(float(s['issue_price'])-float(price))>0.01 for s,_,_ in peers)
            if len(vals)!=1 or price_conflict:
                conflicts.append(dict(ipo_id=r['ipo_id'],field=f,evidence=observations,reason='ambiguous_value_or_price'))
                continue
            v = observations[0][0]
            op = v if f=='open_date' else clean(r.get('open_date'))
            cl = v if f=='close_date' else clean(r.get('close_date'))
            listing = clean(r['listing_date'])
            if (op and op>listing) or (cl and cl>listing) or (op and cl and op>cl):
                conflicts.append(dict(ipo_id=r['ipo_id'],field=f,evidence=observations,reason='invalid_chronology'))
                continue
            proposals.append(dict(ipo_id=r['ipo_id'],field=f,value=v,source_evidence=observations,first_available_utc=None,availability_status='unknown_archival_publication_time',verified_precutoff=False))
        missing = [f for f in FIELDS if clean(r.get(f)) is None and not any(p['ipo_id']==r['ipo_id'] and p['field']==f for p in proposals)]
        if missing:
            queue.append(dict(ipo_id=r['ipo_id'],company=r['company'],market=r['market'],listing_date=clean(r['listing_date']),missing_fields=missing,priority=1 if 'open_date' in missing else 2,request='official exchange issue notice/prospectus with issue window and lot/price terms; preserve publication and retrieval evidence',source_url=clean(r.get('source_url'))))
    run = args.config/'experiments/task09a/runs/exchange-native-v1-a_structural_baseline-e3fd1f7b1594'
    original_manifest = track(run/'dataset_manifest.json')
    if digest(original_manifest) != '4a3f8dcfa6c74f0d8f1d777ac685c441fecd520a5c15869102354ab4667f3f44':
        raise ValueError('09A reference manifest differs from reviewed run')
    expected = json.loads(original_manifest.read_text())['artifact_checksums']
    if digest(run/'eligibility.parquet') != expected['eligibility.parquet']:
        raise ValueError('09A eligibility artifact checksum mismatch')
    exclusion = pd.read_parquet(track(run/'eligibility.parquet'))
    reasons = Counter(str(x) for rs in exclusion.loc[~exclusion.eligible,'abstention_reasons'] for x in rs)
    summary = dict(schema_version='09c-history-v1',network_calls=0,source_mutated=False,india_rows=len(india),open_date_missing_before=int(india.open_date.isna().sum()),matched_target_rows=matched,raw_archive_matched_target_rows=raw_matched,proposed_cells=len(proposals),proposed_open_dates=sum(p['field']=='open_date' for p in proposals),conflicts=len(conflicts),acquisition_rows=len(queue),eligible_09a_before=int(exclusion.eligible.sum()),excluded_09a=int((~exclusion.eligible).sum()),exclusion_reasons=dict(sorted(reasons.items())),eligible_impact='not_rebuilt; candidate metadata alone does not prove eligibility',verified_precutoff_recoveries=0,raw_historical_archives={n:Path('data/raw',n).exists() for n in ['hf_indian_ipo','kaggle','iposcoop']},excluded_sources=['GMP','test fixtures','subscription outcomes'],promotion_decision='none')
    outputs = {'summary.json':summary,'inventory.json':inventory,'proposals.json':proposals,'conflicts.json':conflicts,'acquisition_queue.json':sorted(queue,key=lambda r:(r['priority'],r['market'],r['listing_date'],r['ipo_id']))}
    for name,obj in outputs.items():
        p=args.output/name
        p.write_text(json.dumps(obj,indent=2,default=str)+'\n');p.chmod(0o600)
    assert all(digest(Path(p))==h for p,h in inputs.items()), 'Input changed during recovery'
    manifest=dict(input_sha256=inputs,output_sha256={n:digest(args.output/n) for n in outputs},source_unchanged=True)
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(args.output/'manifest.json').chmod(0o600)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    main()
