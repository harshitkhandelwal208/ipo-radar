#!/usr/bin/env python3
"""Acquire explicitly listed official public PDFs into private review staging."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import urlparse
import urllib.request

ALLOWED = {'nsearchives.nseindia.com', 'www.sebi.gov.in', 'archives.nseindia.com'}

class OfficialRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlparse(newurl)
        if target.scheme != 'https' or target.hostname not in ALLOWED:
            raise ValueError('Redirect left official HTTPS host allowlist')
        return super().redirect_request(req, fp, code, msg, headers, newurl)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path, help='JSON list of {name,url}; no discovery or URL guessing')
    p.add_argument('--output-dir', required=True, type=Path)
    a = p.parse_args()
    out = a.output_dir.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError('Private staging must be outside the repository')
    os.umask(0o077)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    receipts = []
    for item in json.loads(a.manifest.read_text()):
        name, url = item['name'], item['url']
        parsed = urlparse(url)
        if Path(name).name != name or not name.endswith('.pdf') or parsed.scheme != 'https' or parsed.hostname not in ALLOWED:
            raise ValueError('Only named HTTPS official public PDFs are permitted')
        receipt = dict(name=name, url=url, attempted_at=datetime.now(timezone.utc).isoformat(), publication_time_verified=False, database_imported=False)
        try:
            req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0 (public prospectus research)'})
            with urllib.request.build_opener(OfficialRedirect()).open(req, timeout=60) as r:
                if urlparse(r.url).hostname not in ALLOWED:
                    raise ValueError('Redirect left official host allowlist')
                data = r.read(50_000_001)
                receipt.update(final_url=r.url, http_status=r.status, content_type=r.headers.get('Content-Type'))
            if len(data)>50_000_000 or not data.startswith(b'%PDF-') or b'%%EOF' not in data[-2048:]:
                raise ValueError('Invalid/oversized PDF')
            target = out/name
            with tempfile.NamedTemporaryFile(dir=out, delete=False) as f:
                f.write(data)
                temp = Path(f.name)
            temp.replace(target)
            receipt.update(status='downloaded_for_review', bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), retrieved_at=datetime.now(timezone.utc).isoformat())
            extraction = subprocess.run(['python', str(Path(__file__).with_name('extract_filing_financials_09d.py')),str(target),'--output-dir',str(out/'financials')], capture_output=True, text=True)
            receipt['strict_09d_extraction'] = dict(returncode=extraction.returncode, stdout=extraction.stdout.strip(), stderr=extraction.stderr[-2000:])
        except Exception as exc:
            receipt.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        receipts.append(receipt)
        print(json.dumps(receipt), flush=True)
    (out/'receipts.json').write_text(json.dumps(receipts, indent=2)+'\n')

if __name__ == '__main__':
    main()
