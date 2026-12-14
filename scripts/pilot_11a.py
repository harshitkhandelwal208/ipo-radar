#!/usr/bin/env python3
"""Read-only 25-row stratified SME recovery pilot; evidence stays outside Git."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = Path.home() / '.config/ipo-radar/experiments'
STRATA = [('2012-2016', 2012, 2016), ('2017-2020', 2017, 2020),
          ('2021-2023', 2021, 2023), ('2024', 2024, 2024), ('2025-2026', 2025, 2026)]
# Operator-reviewed public facts, never historical availability observations.
REVIEWS = [
    dict(prefix='Kay Cee Energy', file='filings/kay-cee-prospectus.pdf',
         issuer='KAY CEE ENERGY & INFRA LIMITED', open_date='2023-12-28', close_date='2024-01-02',
         price_low=51, price_high=54, pages={1: ['DECEMBER 28, 2023', 'JANUARY 02, 2024'],
         2: ['PRICE BAND:', '51.00', '54.00', '2000']},
         caveat='Truncated audited name; independently corroborate listing date before exact event join.'),
    dict(prefix='Identical Brains', file='scale/identical-brains-prospectus.pdf',
         issuer='IDENTICAL BRAINS STUDIOS LIMITED', open_date='2024-12-18', close_date='2024-12-20',
         price_low=None, price_high=None, pages={1: ['DECEMBER 18,', 'DECEMBER 20, 2024']},
         caveat='Truncated audited name; final prospectus issue price is not a price band. Listing date corroborated by later Simca RHP, not a historical publication receipt.'),
    dict(prefix='Simca Advertising', file='filings/simca-rhp.pdf',
         issuer='SIMCA ADVERTISING LIMITED', open_date='2026-05-08', close_date='2026-05-12',
         price_low=None, price_high=None, pages={3: ['MAY 08, 2026', 'MAY 12, 2026']},
         caveat='RHP leaves band/lot placeholders; broker report supports band 174-183 and listing May 15. Audited lot 1200 denotes minimum application versus broker lot 600; exchange-authored final terms still required.'),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')
    path.chmod(0o600)


def coverage():
    result = subprocess.run([str(ROOT / '.venv/bin/ipo'), 'research', 'dataset', 'coverage', '--json'],
                            cwd=ROOT, check=True, text=True, capture_output=True)
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue', type=Path, default=PRIVATE / 'task09d/priority/acquisition_priority_queue.json')
    parser.add_argument('--evidence-dir', type=Path, default=PRIVATE / 'task09e')
    parser.add_argument('--output-dir', type=Path, default=PRIVATE / 'task11a')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.is_relative_to(ROOT):
        raise ValueError('Private evidence must remain outside repository')
    os.umask(0o077)
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.chmod(0o700)
    audited = ROOT / 'data/processed/ipos.audited-v2.parquet'
    inputs = {str(p): digest(p) for p in [args.queue, audited]}
    before = coverage()
    dump(output / 'coverage-before.json', before)
    queue = json.loads(args.queue.read_text())
    if len({r['audited_row_index'] for r in queue}) != len(queue):
        raise ValueError('Queue has duplicate source rows')
    selected = []
    populations = {}
    for label, first, last in STRATA:
        rows = [r for r in queue if r['market'] == 'IN_SME' and first <= int(r['listing_date'][:4]) <= last]
        rows.sort(key=lambda r: r['priority_rank'])
        populations[label] = len(rows)
        # Include existing-evidence controls and the earliest priority row, then
        # evenly spaced ranks. This is purposive stratification, not random inference.
        anchors = [r for r in rows if any(r['company'].startswith(v['prefix']) for v in REVIEWS)]
        chosen = {r['audited_row_index']: r for r in anchors + rows[:1]}
        for i in range(5):
            r = rows[round(i * (len(rows) - 1) / 4)]
            if len(chosen) < 5:
                chosen.setdefault(r['audited_row_index'], r)
        for r in rows:
            if len(chosen) == 5:
                break
            chosen.setdefault(r['audited_row_index'], r)
        if len(chosen) != 5:
            raise ValueError('Need exactly five rows per stratum')
        selected.extend(dict(r, pilot_stratum=label) for r in sorted(chosen.values(), key=lambda r: r['priority_rank']))
    receipts = {}
    for path in args.evidence_dir.rglob('receipts.json'):
        for item in json.loads(path.read_text()):
            if item.get('status') == 'downloaded_for_review':
                receipts[path.parent / item['name']] = item
    results = []
    evidence_hashes = {}
    for row in selected:
        result = dict(row, recovery=None, match_status='no_document_in_reused_inventory',
                      verified_precutoff=False, eligible_gain=0)
        reviews = [v for v in REVIEWS if row['company'].startswith(v['prefix'])]
        if reviews:
            if len(reviews) != 1 or sum(r['company'].startswith(reviews[0]['prefix']) for r in queue) != 1:
                raise ValueError('Ambiguous prefix needs manual review')
            review = reviews[0]
            pdf = args.evidence_dir / review['file']
            receipt = receipts[pdf]
            if digest(pdf) != receipt['sha256']:
                raise ValueError('PDF receipt hash mismatch')
            text = subprocess.run(['pdftotext', '-layout', str(pdf), '-'], check=True, capture_output=True, text=True).stdout
            pages = text.split('\f')
            if review['issuer'] not in pages[0]:
                raise ValueError('Issuer cover mismatch')
            excerpts = []
            for page, tokens in review['pages'].items():
                if not all(token in pages[page-1] for token in tokens):
                    raise ValueError(f'Expected issue-term tokens missing: {pdf.name}, page {page}')
                excerpts.append(dict(pdf_page=page, required_tokens=tokens, text=pages[page-1]))
            evidence_hashes[str(pdf)] = digest(pdf)
            recovery = {k: review[k] for k in ['issuer', 'open_date', 'close_date', 'price_low', 'price_high', 'caveat']}
            recovery.update(source_url=receipt['url'], source_sha256=receipt['sha256'], retrieved_at=receipt['retrieved_at'],
                            publication_time_verified=False, verified_precutoff=False, operator_association=True)
            result.update(recovery=recovery, match_status='provisional_truncated_name_event_join_pending')
            dump(output / f"evidence-{row['audited_row_index']}.json", dict(recovery=recovery, excerpts=excerpts))
        results.append(result)
    after = coverage()
    dump(output / 'coverage-after.json', after)
    # Runtime telemetry varies between read-only calls; compare all semantic fields.
    semantic_before = {k: v for k, v in before.items() if k != 'performance'}
    semantic_after = {k: v for k, v in after.items() if k != 'performance'}
    if semantic_before != semantic_after:
        raise ValueError('Coverage changed during read-only pilot; investigate before interpreting')
    if any(digest(Path(p)) != h for p, h in {**inputs, **evidence_hashes}.items()):
        raise ValueError('Source changed during pilot')
    known = lambda key: sum(r[key] is not None for r in results)
    recovered = [r for r in results if r['recovery']]
    summary = dict(created_at=datetime.now(timezone.utc).isoformat(), queue_rows=len(queue), sample_rows=len(results),
                   stratum_population=populations, sample_by_stratum=dict(Counter(r['pilot_stratum'] for r in results)),
                   selection='Five per listing era; force three existing-evidence controls and first priority row, fill evenly spaced ranks; purposive, no population extrapolation',
                   baseline_known={key: known(key) for key in ['open_date', 'close_date', 'price_low', 'price_high']},
                   candidate_official_document_recoveries=dict(open_date=len(recovered), close_date=len(recovered),
                       price_band=sum(r['recovery']['price_low'] is not None and r['recovery']['price_high'] is not None for r in recovered)),
                   candidate_remaining_missing=dict(open_date=sum(r['open_date'] is None and not r['recovery'] for r in results),
                       close_date=sum(r['close_date'] is None and not r['recovery'] for r in results),
                       price_band=sum(r['recovery'] is None or r['recovery']['price_low'] is None for r in results)),
                   provisional_event_matches=len(recovered), exact_event_joins_approved=0, no_reused_document=len(results)-len(recovered),
                   verified_precutoff_recoveries=0, actual_eligible_gain=0, coverage_unchanged=True,
                   network_calls=0, database_imported=False, training_changed=False, source_unchanged=True,
                   source_hashes={**inputs, **evidence_hashes})
    dump(output / 'pilot-rows.json', results)
    dump(output / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
