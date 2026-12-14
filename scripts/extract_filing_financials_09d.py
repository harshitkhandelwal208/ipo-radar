#!/usr/bin/env python3
"""Conservative, offline layout-table extractor; never writes import manifests or DBs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from datetime import datetime, timezone
from decimal import Decimal

TITLE = re.compile(r'^\s*Restated Consolidated Statement of Profit (?:&|and) Loss\s*', re.I)
DATE = re.compile(r'\b(?:\d{2}\.\d{2}\.\d{4}|\d{1,2} [A-Za-z]+ \d{4})\b')
NUMBER = re.compile(r'(?<![\w.])\(?-?\d[\d,]*\.\d{2}\)?(?![\w.])')


def unique_row(lines, pattern):
    found = [line for line in lines if re.search(pattern, line, re.I)]
    if len(found) != 1:
        raise ValueError(f'Expected exactly one row for {pattern}; found {len(found)}')
    return found[0]


def extract_page(page, index):
    lines = page.splitlines()
    titles = [i for i, line in enumerate(lines) if TITLE.match(line)]
    if len(titles) != 1:
        raise ValueError('Ambiguous statement heading')
    start = titles[0]
    revenue = unique_row(lines[start:], r'^\s*(?:[IVX]+\s+)?Revenue from operations\s{2,}')
    profit = unique_row(lines[start:], r'^\s*(?:[IVX]+\s+)?Profit\s*(?:/\s*\(Loss\))?\s+for the (?:period\s*/\s*)?year\b(?! attributable)')
    header = lines[start:lines.index(revenue)]
    units = [line for line in header if re.search(r'all amounts.*(?:₹|INR).*million', line, re.I)]
    if len(units) != 1:
        raise ValueError('Explicit unambiguous INR million unit required')
    date_lines = [(i, list(DATE.finditer(line))) for i, line in enumerate(header) if DATE.search(line)]
    if len(date_lines) != 1:
        raise ValueError('Expected one period date header line')
    date_index, dates = date_lines[0]
    if len(dates) < 2:
        raise ValueError('Insufficient period columns')
    if not re.search(r'tax expense', '\n'.join(lines[lines.index(revenue):lines.index(profit)]), re.I):
        raise ValueError('PAT row lacks preceding tax expense evidence')
    values = []
    for row in (revenue, profit):
        cells = NUMBER.findall(row)
        if len(cells) != len(dates):
            raise ValueError('Amount/period column count mismatch')
        values.append([str(Decimal(c.replace(',', '').replace('(', '-').replace(')', ''))) for c in cells])
    centers = [(d.start() + d.end()) / 2 for d in dates]
    records, excluded = [], []
    for n, date in enumerate(dates):
        left = int((centers[n-1] + centers[n]) / 2) if n else int(centers[n] - (centers[1]-centers[0])/2)
        right = int((centers[n] + centers[n+1]) / 2) if n+1 < len(dates) else int(centers[n]+(centers[n]-centers[n-1])/2)
        label = ' '.join(line[left:right].strip() for line in header[max(0,date_index-2):date_index])
        raw = date.group()
        parsed = datetime.strptime(raw, '%d.%m.%Y' if '.' in raw else '%d %B %Y')
        if re.search(r'(?:six months|period)', label, re.I):
            excluded.append({'date': parsed.date().isoformat(), 'header': label})
            continue
        if not re.search(r'year ended', label, re.I) or (parsed.month, parsed.day) != (3,31):
            raise ValueError(f'Unrecognized annual period header: {label!r}')
        records.append({'fiscal_year': parsed.year, 'year_ended': parsed.date().isoformat(), 'unit': 'INR_million', 'revenue_from_operations': values[0][n], 'profit_after_tax': values[1][n], 'pdf_page': index})
    if not records or len({r['fiscal_year'] for r in records}) != len(records):
        raise ValueError('Missing/duplicate annual periods')
    for row in (revenue, profit):
        for n, cell in enumerate(NUMBER.finditer(row)):
            center = (cell.start() + cell.end()) / 2
            lower = (centers[n-1] + centers[n]) / 2 if n else centers[n] - (centers[1]-centers[0])/2
            upper = (centers[n] + centers[n+1]) / 2 if n+1 < len(centers) else centers[n] + (centers[n]-centers[n-1])/2
            if not lower <= center <= upper:
                raise ValueError('Amount is not aligned to its period column')
    return {'basis': 'restated consolidated statement of profit and loss', 'pdf_page': index, 'records': records, 'excluded_interim_columns': excluded, 'evidence': {'heading': lines[start], 'unit': units[0], 'period_header': header, 'revenue_row': revenue, 'profit_after_tax_row': profit}}


def extract(pdf):
    data = pdf.read_bytes()
    if not data.startswith(b'%PDF-') or b'%%EOF' not in data[-2048:]:
        raise ValueError('Invalid PDF envelope')
    run = subprocess.run(['pdftotext', '-layout', str(pdf), '-'], capture_output=True, check=True)
    pages = run.stdout.decode('utf-8', errors='strict').split('\f')
    candidates = [(i,p) for i,p in enumerate(pages,1) if any(TITLE.match(line) for line in p.splitlines()) and re.search(r'^\s*(?:[IVX]+\s+)?Revenue from operations\s{2,}', p, re.I | re.M)]
    if len(candidates) != 1:
        raise ValueError(f'Expected exactly one statement page; found {len(candidates)}')
    i, page = candidates[0]
    result = extract_page(page, i)
    result.update(schema_version=1, status='extracted_for_review', source_pdf=pdf.name, sha256=hashlib.sha256(data).hexdigest(), extracted_at=datetime.now(timezone.utc).isoformat(), method='pdftotext -layout; strict heading, units, period columns and row labels', publication_time_inferred=False, database_imported=False)
    return result, page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdf', type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    args.output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    result, page = extract(args.pdf)
    base = args.output_dir / args.pdf.stem
    base.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')
    base.with_suffix('.evidence.txt').write_text(page)
    print(json.dumps({'file':args.pdf.name, 'pdf_page': result['pdf_page'], 'annual_records':len(result['records']), 'status': result['status']}))

if __name__ == '__main__':
    main()
