# Task 09C — official SEBI red herring filings

Both links below resolve to SEBI-hosted PDF documents whose extracted text includes the issuer name and a dated Red Herring Prospectus cover. One ordinary HTTPS GET per URL returned HTTP 200 and a valid PDF. Private staged copies are at `~/.config/ipo-radar/experiments/task09c/filings/` (directory mode 0700, files mode 0600); no database import was attempted.

| Issuer | Filing date stated in document | Official SEBI document | Accessibility/evidence |
|---|---|---|---|
| Mahanadi Coalfields Limited | November 13, 2026 | [Red Herring Prospectus (SEBI PDF)](https://www.sebi.gov.in/sebi_data/attachdocs/nov-2026/1794811073968.pdf) | Accessible; extracted cover identifies Mahanadi Coalfields Limited and states “Dated November 13, 2026.” Offer price and aggregate amount remain bracketed placeholders in the offer summary, so do not transcribe those as actual terms. Face value ₹2 appears in the offer description. |
| Foodlink F&B Holdings (India) Limited | November 19, 2026 | [Red Herring Prospectus (SEBI PDF)](https://www.sebi.gov.in/sebi_data/attachdocs/nov-2026/1795156924590.pdf) | Accessible; extracted cover identifies issuer and date. Face value ₹2 appears in the offer description; offer price, share count and aggregate amount are placeholders there. |

## Download receipts

UTC receipt times below were recorded immediately after each successful response body was read; they are acquisition metadata, not asserted SEBI publication timestamps. Each body passed a basic PDF signature (`%PDF-`) and trailing `%%EOF` check. SHA-256 is over the staged bytes.

| Staged file | HTTP | Bytes | SHA-256 | Actual UTC receipt |
|---|---:|---:|---|---|
| `mahanadi-coalfields-rhp.pdf` | 200 | 13,187,872 | `d9b2e2dd66287a9ae108d8ad83bdb25d016d83a1b3cb536a0774395c8664c3bb` | `2026-12-14T10:37:28.220307+00:00` |
| `foodlink-rhp.pdf` | 200 | 7,974,854 | `aea74a0811bdf223c4373a0c03d8b48e811fb76f9e7f2345810e188adc2e00f9` | `2026-12-14T10:37:30.090481+00:00` |

## Existing local import contract

`src/ipo_radar/live/filing_import.py` accepts a local operator-prepared schema-version-1 JSON manifest adjacent to one PDF basename. Required provenance fields are `ipo_id`, `issuer_name`, `filing_type` (`RHP` here), `source_url` (public HTTP(S), no query/fragment), `pdf_path`, lowercase/uppercase 64-character SHA-256, and timezone-aware ISO `published_at`. The observed date on a cover alone does **not** establish a timezone-aware publication timestamp or actual receipt/availability time; do not invent either. `received_at` and `available_at` are assigned by the importer from actual local run time.

`issue_terms` must contain at least one supported term, each with a positive page number and explicit unit: financial terms include `INR` or, where permitted, `INR_crore`; dates use ISO `date`; lot size uses integer `shares`. Supported terms are listed in the importer. Record page evidence for every transcribed term. The PDF must be locally present, start with `%PDF-`, end with `%%EOF` in its final 2KB, and match the manifest SHA-256. A successful import labels transcription as operator-transcribed and explicitly leaves independent PDF-content verification false; checksum only verifies local byte integrity.

No manifests were created and the importer was not run; no database or import-store data was written. Staged PDF bytes are private local evidence only. The cover-level observations do not establish a timezone-aware publication timestamp; use only independently evidenced publication data if preparing a later operator manifest.
