# Task 09E — scaled official filing acquisition and reviewed fundamentals

Research performed December 14, 2026. All PDFs, receipts, annotations and row evidence remain outside Git under `~/.config/ipo-radar/experiments/task09e/` (directories 0700, files 0600). No import, training, promotion, production data edit or historical availability inference occurred.

## Reusable acquisition

`scripts/acquire_filings_09e.py` takes a private JSON list of `{name,url}` and `--output-dir`. It permits HTTPS downloads only from explicit NSE archive/SEBI hosts, rejects redirects outside those hosts before following them, validates the PDF envelope, caps response size at 50 MB, atomically replaces downloaded PDF files, and writes actual UTC retrieval times, bytes, SHA-256 and extraction diagnostics. It never guesses URLs or bypasses access controls. Per-item failures are retained as failed receipts and do not stop the rest of the batch; inspect receipt statuses, not only process exit status. Repeated runs replace the batch receipts; a failed download does not remove a previously downloaded PDF.

Example:

```bash
python scripts/acquire_filings_09e.py ~/.config/ipo-radar/experiments/task09e/manifest.json \
  --output-dir ~/.config/ipo-radar/experiments/task09e/filings
```

Four batches fetched **8 prospectus-family PDFs** (4 NSE, 4 SEBI) and one NSE-hosted SMC Global supporting annual report. All nine returned HTTP 200 and valid PDFs. URLs are retained in private receipts. Kay Cee and Simca use the exact official sources documented in [09D](TASK_09D.md); Danish and Identical Brains were discovered by official-domain search; SEBI URLs came from public search results. Host provenance is not issuer/entity reconciliation: three numbered SEBI documents and Identical Brains remain unreviewed for financial extraction.

| PDF | Bytes | SHA-256 |
|---|---:|---|
| `kay-cee-prospectus.pdf` | 6,872,944 | `18f0811273c02be50a4dc48de5146dbec3b9f3de50409b2734ef5c921d97675b` |
| `simca-rhp.pdf` | 10,134,411 | `f014e1de0852b9dbc6b141134cbdc7373ceb5fa62384d872b4df91100e2e5026` |
| `danish-prospectus.pdf` | 4,079,828 | `ca2cd546841d09ea2a404bb617e9f161d4da95d422b7b7e3f7f613857acb2c4b` |
| `identical-brains-prospectus.pdf` | 10,946,995 | `a99523b4b256c15338201a46d6a093d0ecb9d6bf331e19fa632d02ee605eed4e` |
| `sebi-1735867803605-630.pdf` | 6,400,077 | `be0d5793c44782d12481efed64299f3272f122cc78700399cb0f564394b079af` |
| `sebi-1780048215478.pdf` | 8,394,733 | `307e19f4e7683ab126d2e7cc142cfdcca4b8b9d37fd1a963d1e5f4cea2ba33fe` |
| `sebi-1764331093856.pdf` | 3,342,414 | `bb91eb465688013c48caaa947f81073c95bc198e2a50dbb46933ce420a6a5509` |
| `sebi-1765366208348-1032.pdf` | 8,169,352 | `7ae4754b66e098611bae250b8bbdd4750c0affca8ef7e97c08e050a5fe7f4b37` |
| `smc-global-annual-report.pdf` | 18,009,492 | `9bd5df87cd8b1a90cff3c0449d9c72e1594a6630613fa90f1e0cb398c588e0d6` |

## Extraction and additional fundamentals

Every downloaded PDF was passed to the unchanged `scripts/extract_filing_financials_09d.py`. **Zero of eight new prospectuses passed**: seven had no matching strict statement candidate; the November 2025 SEBI PDF had a candidate but no supported PAT row. The annual report also failed. These are explicit unsupported-layout results, not financial zeros or missing-profit claims. The extractor was not relaxed to manufacture automated coverage.

`scripts/review_filing_pages_09e.py` separately validates operator-supplied annotations against the exact PDF SHA, page, required unit/header text and unique complete financial rows. Manual period/column associations are explicitly labelled; no automatic universal parser claim is made. It preserves original units and amounts, excludes named interim columns, and writes review artifacts rather than filing-import manifests. The evidence files contain full source pages. Reviewed statement pages include preceding tax-expense rows; PAT is profit after tax, before other comprehensive income.

```bash
python scripts/review_filing_pages_09e.py ~/.config/ipo-radar/experiments/task09e/annotations.json \
  --output-dir ~/.config/ipo-radar/experiments/task09e/reviewed
```

Twelve additional annual revenue/PAT pairs were reviewed across four issuers. Three issuers use INR lakh (1 lakh = 0.1 million); Dhoot uses INR million. No conversion was applied in these review artifacts.

| Issuer / basis | PDF page (printed) | FY ended March 31 | Unit | Revenue from operations | PAT |
|---|---:|---:|---|---:|---:|
| Kay Cee / standalone | 145 (F-6) | 2023 | INR lakh | 6,109.18 | 550.71 |
| Kay Cee / standalone | 145 (F-6) | 2022 | INR lakh | 4,959.36 | 310.05 |
| Kay Cee / standalone | 145 (F-6) | 2021 | INR lakh | 3,477.33 | 187.47 |
| Simca / standalone | 227 (F-7) | 2025 | INR lakh | 7,494.46 | 997.52 |
| Simca / standalone | 227 (F-7) | 2024 | INR lakh | 4,930.50 | 577.58 |
| Simca / standalone | 227 (F-7) | 2023 | INR lakh | 1,195.57 | 156.61 |
| Dhoot / consolidated | 345 (341) | 2025 | INR million | 34,448.63 | 3,538.87 |
| Dhoot / consolidated | 345 (341) | 2024 | INR million | 27,977.26 | 2,987.48 |
| Dhoot / consolidated | 345 (341) | 2023 | INR million | 21,258.61 | 1,639.06 |
| Danish / standalone | 212 (209) | 2024 | INR lakh | 33,247.67 | 3,807.36 |
| Danish / standalone | 212 (209) | 2023 | INR lakh | 18,870.06 | 857.09 |
| Danish / standalone | 212 (209) | 2022 | INR lakh | 14,863.36 | 524.88 |

Danish also has a separate consolidated statement covering FY2024; its standalone three-year series above must not be merged under a consolidated basis. Excluded interim columns: Kay Cee June 2023 quarter, Simca April–December 2025, Dhoot April–December 2025, Danish June 2024 quarter. Dhoot has not been joined to a historical IPO event.

## Dates and quantity semantics

Kay Cee's downloaded prospectus reproduces [the prior official date sample](SME_DATE_SAMPLE.md): public opening December 28, 2023, closing January 2, 2024; anchor December 27 is distinct. PDF page 2 specifies 2,000 shares minimum/increment. The final prospectus dated January 3, 2024 is retrospective and cannot establish a pre-open publication time.

Simca's May 1, 2026 RHP cover (PDF page 1) explicitly gives public May 8–12, with May 7 anchor bidding. PDF page 311 states minimum two lots per application above INR 2 lakh. PDF pages 9/311/319 leave actual lot shares as placeholders, so this RHP alone cannot establish 600. The [NSE-hosted SMC report screenshot, PDF page 125](https://nsearchives.nseindia.com/annual_reports/AR_29339_SMCGLOBAL_2025_2026_A_18009492_04062026164800.pdf#page=125) states lot 600. Combining those sources yields a **600-share lot** and a **1,200-share minimum individual application** (two lots; INR 219,600 at INR 183). Thus the audited 1,200 field is consistent with minimum application quantity, not a genuine disagreement in trading lot. Keep the two fields separate in any future proposal. SMC is a broker-authored report hosted by NSE, not an exchange-authored issue notice; final numeric lot verification against an exchange issue circular/final prospectus remains an acquisition priority. No audited row was overwritten.

## Eligibility and integrity

An actual read-only `ipo research dataset coverage --json` run after acquisition reports A eligible **1,147**, B **2,148**, and C–G **0** each. This agrees with [09A](TASK_09A.md): **actual increase is zero**. New retrospective financial tables are not pre-cutoff observations: all receipts/annotations retain `publication_time_verified=false`, and reviewed records retain `verified_precutoff=false`. Today’s retrieval timestamp is never backdated to a filing's printed date. No missing price/lot, stable event identity, publication timing, source semantics or market context gate is waived. Two post-acquisition read-only runs are recorded privately as `coverage-before.json` and `coverage-after.json` (these filenames mean before/after review-script validation, not before/after ingestion). Both have identical coverage content hash `68f70129b6a9d2b31e1ecb85314bae30cc7f2a06353a61b5b95349837cf23425` and identical eligible counts. No counterfactual repaired-data build was performed.

Validation includes successful runs of both scripts, Python compilation, and rejection of modified SHA, altered PAT row, duplicate annual period and annual/interim overlap annotations. These checks verify exact evidence preservation and annotation sanity; they do not independently audit issuer accounts or prove manual period associations. No downloads or row-level artifacts were committed.
