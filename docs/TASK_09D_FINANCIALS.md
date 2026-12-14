# Task 09D — repeatable offline filing financial extraction

`scripts/extract_filing_financials_09d.py` runs local `pdftotext -layout` against a supplied PDF. It has no issuer names, page indices, fiscal years, or amounts embedded in extraction logic. It discovers the consolidated profit and loss statement with a revenue row, requires exactly one matching page, explicit INR/₹ million units, annual/interim date headings, unique revenue and profit-after-tax rows, tax-expense evidence before PAT, and matching numeric column counts and layout alignment. Unknown headings, dates, units, missing values, duplicate rows or statement candidates fail with a nonzero exit before writing new output. Supported dates are numeric day.month.year or English day month year; supported annual periods end March 31. Unsupported layouts require review rather than guesses. This is a deliberately narrow extractor, not a universal PDF parser or independent audit.

Run from the repository root (no network):

```bash
python scripts/extract_filing_financials_09d.py \
  ~/.config/ipo-radar/experiments/task09c/filings/mahanadi-coalfields-rhp.pdf \
  --output-dir ~/.config/ipo-radar/experiments/task09d/financials
python scripts/extract_filing_financials_09d.py \
  ~/.config/ipo-radar/experiments/task09c/filings/foodlink-rhp.pdf \
  --output-dir ~/.config/ipo-radar/experiments/task09d/financials
```

Both completed locally on December 14, 2026. Private output directory is mode 0700; each JSON and full discovered-page `.evidence.txt` is mode 0600. JSON includes actual extraction time, original PDF SHA-256, one-based PDF page index, raw table headers/rows, basis, unit, annual records and excluded interim headers. A repeated successful run replaces the corresponding output; failures leave any earlier output untouched, so use exit status and extraction time. These artifacts are review evidence, not import manifests. No database import, publication timestamp inference, backdating, or network calls occurred.

| PDF | Discovered PDF page | PDF SHA-256 |
|---|---:|---|
| `mahanadi-coalfields-rhp.pdf` | 325 | `d9b2e2dd66287a9ae108d8ad83bdb25d016d83a1b3cb536a0774395c8664c3bb` |
| `foodlink-rhp.pdf` | 314 | `aea74a0811bdf223c4373a0c03d8b48e811fb76f9e7f2345810e188adc2e00f9` |

Hashes agree with the [09C receipts](TASK_09C_FILINGS.md). Printed pages visible in extracted page text are 321 and 309 respectively; extraction uses PDF page indices.

## Reconciliation with 09C

All four FY2026/FY2025 revenue and PAT pairs match [TASK_09C_FUNDAMENTALS.md](TASK_09C_FUNDAMENTALS.md) exactly. The repeatable extraction additionally captures FY2024. Amounts below are INR million, with no conversion; PAT is total group profit after tax, before comprehensive income and attribution.

| Issuer | Fiscal year ended March 31 | Revenue from operations | PAT |
|---|---:|---:|---:|
| Mahanadi Coalfields | 2026 | 305,495.90 | 106,981.20 |
| Mahanadi Coalfields | 2025 | 313,530.20 | 108,251.20 |
| Mahanadi Coalfields | 2024 | 316,343.50 | 118,415.50 |
| Foodlink F&B Holdings (India) | 2026 | 5,674.99 | 291.07 |
| Foodlink F&B Holdings (India) | 2025 | 4,508.61 | 142.61 |
| Foodlink F&B Holdings (India) | 2024 | 3,771.93 | -153.52 |

September interim columns were identified and excluded: two for Mahanadi (2026/2025), one for Foodlink (2026). Parenthesized Foodlink FY2024 loss is normalized to a negative decimal string. Numeric strings preserve decimal precision.

Validation: both real staged PDFs extracted successfully; for each discovered page, mutations removing the unit, duplicating the revenue row, or removing one PAT amount were rejected. Source hashes, discovered pages, periods and every 09C sample amount were checked against the prior report. No issuer-name recognition is claimed: issuer association comes from the supplied staged filename and prior source receipt, retained with its byte hash. Scanned PDFs, split tables, alternate units, duplicate statements and unfamiliar labels need operator review and are not silently accepted.
