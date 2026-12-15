#!/usr/bin/env python3
"""Validate operator-reviewed financial annotations against exact local PDF page rows.

Annotations remain private review artifacts. Column/period associations are manual;
this is not an automatic layout parser or an import manifest generator.
"""
import argparse
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

NUMBER = re.compile(r'(?<![\w.])\(?-?\d[\d,]*\.\d{2}\)?(?![\w.])')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('annotations',type=Path)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    out=a.output_dir.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError('Private output must be outside repository')
    os.umask(0o077)
    out.mkdir(parents=True,exist_ok=True,mode=0o700)
    results=[]
    for spec in json.loads(a.annotations.read_text()):
        pdf=Path(spec['pdf']).expanduser()
        data=pdf.read_bytes()
        if hashlib.sha256(data).hexdigest()!=spec['sha256']:
            raise ValueError('Source hash mismatch')
        pages=subprocess.check_output(['pdftotext','-layout',str(pdf),'-']).decode().split('\f')
        page=pages[spec['pdf_page']-1]
        for text in spec['required_evidence']:
            if text not in page: raise ValueError(f'Missing exact page evidence: {text}')
        parsed={}
        for field,row in spec['rows'].items():
            if page.splitlines().count(row)!=1: raise ValueError('Row missing or duplicated')
            parsed[field]=[str(Decimal(n.replace(',','').replace('(','-').replace(')',''))) for n in NUMBER.findall(row)]
        if len({len(v) for v in parsed.values()})!=1: raise ValueError('Unequal columns')
        columns=spec['reviewed_annual_columns']
        if not columns or len({c['year_ended'] for c in columns}) != len(columns) or len({c['index'] for c in columns}) != len(columns):
            raise ValueError('Missing or duplicate annual columns')
        if any(not re.fullmatch(r'\d{4}-03-31', c['year_ended']) or not isinstance(c['index'], int) or c['index'] < 0 for c in columns):
            raise ValueError('Invalid annual column annotation')
        if set(c['index'] for c in columns) & set(c['index'] for c in spec['excluded_columns']):
            raise ValueError('Included/excluded column overlap')
        records=[]
        for col in spec['reviewed_annual_columns']:
            records.append(dict(year_ended=col['year_ended'],unit=spec['unit'],**{k:v[col['index']] for k,v in parsed.items()}))
        result=dict(issuer=spec['issuer'],source_pdf=pdf.name,sha256=spec['sha256'],pdf_page=spec['pdf_page'],unit=spec['unit'],basis=spec['basis'],records=records,excluded_columns=spec['excluded_columns'],status='operator_reviewed_not_imported',column_association='manual_review',publication_time_verified=False,verified_precutoff=False,reviewed_at=datetime.now(timezone.utc).isoformat())
        (out/(pdf.stem+'.evidence.txt')).write_text(page)
        results.append(result)
    (out/'reviewed-financials.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({'issuers':len(results),'annual_records':sum(len(r['records']) for r in results),'database_imported':False}))
if __name__=='__main__': main()
