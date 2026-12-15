#!/usr/bin/env python3
"""Offline row-level acquisition priority queue; no training or source mutations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/processed/ipos.audited-v2.parquet'))
    parser.add_argument('--output', type=Path, default=Path.home()/'.config/ipo-radar/experiments/task09d/priority')
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path.cwd().resolve()):
        raise ValueError('Private queue must be outside the repository')
    os.umask(0o077)
    before = sha256(args.input)
    frame = pd.read_parquet(args.input)
    fields = ['ipo_id', 'company', 'symbol', 'market', 'country', 'exchange', 'listing_date', 'open_date', 'close_date', 'currency', 'price_low', 'price_high', 'issue_price', 'lot_size', 'issue_size_m', 'fresh_issue_pct', 'source', 'source_url', 'list_open_gain_pct']
    if not set(fields).issubset(frame.columns):
        raise ValueError('Audited schema missing matching fields')
    mask = (frame.market.isin(['IN_MAIN', 'IN_SME']) & frame.open_date.isna()
            & frame.list_open_gain_pct.notna() & frame.lot_size.gt(0) & frame.issue_size_m.gt(0))
    selected = frame.loc[mask, fields].copy()
    selected.insert(0, 'audited_row_index', frame.index[mask])
    selected['missing_close_date'] = selected.close_date.isna()
    selected['missing_price_low'] = selected.price_low.isna()
    selected['missing_price_high'] = selected.price_high.isna()
    selected['missing_price_band'] = selected.missing_price_low | selected.missing_price_high
    selected['additional_missing_terms'] = selected.missing_close_date.astype(int) + selected.missing_price_band.astype(int)
    selected = selected.sort_values(['additional_missing_terms', 'market', 'listing_date', 'ipo_id', 'audited_row_index'], na_position='last', kind='stable')
    selected.insert(0, 'priority_rank', range(1, len(selected)+1))
    selected['acquisition_request'] = 'Official issue window and price band evidence; exact issuer/market/listing-date match; retain publication and retrieval provenance'
    selected['verified_precutoff'] = False
    selected['availability_status'] = 'unknown_pending_acquisition'
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    queue = args.output/'acquisition_priority_queue.json'
    queue.write_text(selected.to_json(orient='records', date_format='iso', indent=2)+'\n')
    if sha256(args.input) != before:
        raise ValueError('Audited source changed during derivation')
    summary = dict(created_at=datetime.now(timezone.utc).isoformat(), input=str(args.input), input_sha256=before,
                   outcome_field='list_open_gain_pct', outcome_rule='non-null, including zero; acquisition selection only',
                   selection='IN_MAIN or IN_SME; missing open_date; non-null outcome; positive lot_size and issue_size_m',
                   ranking='fewest additional missing close-date/price-band groups, then market, listing date, ID and source row index',
                   source_rows=len(frame), candidates=len(selected), markets={str(k):int(v) for k,v in selected.market.value_counts().items()},
                   missing_close_date=int(selected.missing_close_date.sum()), missing_price_band=int(selected.missing_price_band.sum()),
                   missing_price_low=int(selected.missing_price_low.sum()), missing_price_high=int(selected.missing_price_high.sum()),
                   duplicate_ipo_id_rows=int(selected.ipo_id.duplicated(keep=False).sum()), missing_listing_date=int(selected.listing_date.isna().sum()),
                   queue_sha256=sha256(queue), network_calls=0, source_unchanged=True, training_changed=False, eligibility_gain_demonstrated=0)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__ == '__main__':
    main()
