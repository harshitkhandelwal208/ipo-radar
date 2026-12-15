# Task 11A — 25-issue stratified recovery pilot

Run on December 14, 2026 with `scripts/pilot_11a.py`. This is a bounded reuse pilot over the existing 09D SME acquisition queue and 09E private documents. It performs no new network acquisition, import, audited-data edit, training or promotion. All selected rows, PDF excerpts, provenance and coverage snapshots remain under `~/.config/ipo-radar/experiments/task11a/`, outside Git, with directory mode 0700 and file mode 0600.

```bash
.venv/bin/python scripts/pilot_11a.py
```

The script accepts alternate `--queue`, `--evidence-dir` and `--output-dir` paths; output inside the repository is rejected. It verifies PDFs against actual 09E receipt SHA-256 values, issuer cover names and reviewed page tokens, and checks that the queue, audited dataset and referenced PDFs remain unchanged. Page-token checks validate evidence preservation, not an automatic universal parser or exact event reconciliation.

## Selection and denominator

The [09D priority queue](TASK_09D.md) contains 848 SME issues missing opening dates, with a known listing-open outcome, positive issue size and positive lot quantity. All 848 lack price bands; 847 also lack closing dates.

| Listing era | Queue population | Pilot rows |
|---|---:|---:|
| 2012–2016 | 173 | 5 |
| 2017–2020 | 150 | 5 |
| 2021–2023 | 123 | 5 |
| 2024 | 123 | 5 |
| 2025–2026 | 279 | 5 |
| Total | 848 | 25 |

Within each era, force inclusion of existing-evidence controls (Kay Cee, Identical Brains and Simca) and the first priority row, then fill from evenly spaced priority ranks and earliest unused ranks if needed. This includes the queue's sole known closing-date control, Focus Business Solution. Selection is deterministic and purposive. Recovery rates must not be extrapolated to 848 issues: the three positive controls deliberately favor existing documents, and this is not a random sample or a completed 25-issuer web search.

## Known terms, candidate recoveries and ambiguity

Baseline pilot fields: **0/25 opening dates, 1/25 closing dates, 0/25 price bands** known. Reused official-hosted documents support **three candidate public issue windows** and **one candidate numeric price band**. Counting those provisional candidates would leave **22 opening dates, 21 closing dates and 24 bands missing**. Without approving event joins, audited known/missing counts remain unchanged.

| Candidate | Reviewed public issue window | Band evidence | Outstanding reconciliation |
|---|---|---|---|
| Kay Cee Energy & Infra | Dec 28, 2023–Jan 2, 2024 | ₹51–54, final prospectus PDF page 2 | Audited name truncated; independently corroborate exact listing-event join |
| Identical Brains Studios | Dec 18–20, 2024 | Final ₹54 issue price does not establish both band endpoints | Audited name truncated; later Simca RHP mentions Dec 26 listing, but publication availability remains unknown |
| Simca Advertising | May 8–12, 2026 | Official RHP has placeholders; broker report separately supports ₹174–183 | Audited name truncated; final exchange-authored numeric terms and event reconciliation pending |

The public opening is distinct from anchor bidding (Kay Cee Dec 27; Identical Dec 17; Simca May 7). Kay Cee's final prospectus and Identical's final prospectus are retrospective. A printed filing date is not a verified historical publication timestamp. Simca's 600-share broker lot and the audited 1,200-share minimum individual application remain separate concepts, as explained in [09E](TASK_09E.md). No quantity field is overwritten.

Sources reused are the [Kay Cee prospectus](https://nsearchives.nseindia.com/emerge/corporates/content/KayCeeEnergy_PROSP.pdf), the [Simca RHP](https://nsearchives.nseindia.com/emerge/corporates/content/SimcaAdvertisingLimited_RHP.pdf), and the downloaded NSE-hosted Identical Brains prospectus whose exact URL, hash, retrieval timestamp and page excerpts remain in private 09E receipts and 11A evidence. The [SMC report](https://nsearchives.nseindia.com/annual_reports/AR_29339_SMCGLOBAL_2025_2026_A_18009492_04062026164800.pdf#page=125) is broker-authored supporting context, not an exchange-authored issue notice. Its numeric band is excluded from the one official-document band recovery count.

**Three provisional/ambiguous event matches; zero exact event joins approved.** These are unique issuer-prefix candidates within the queue, not proven identity collisions. The other **22** sampled issues have no matching issuer filing in the reused review inventory; this does not establish that official evidence is unavailable on the web. The unused SEBI documents and Danish filing are not assigned to historical events by fuzzy name matching.

## Actual eligibility and validation

**Actual eligible gain: zero.** All three candidate recoveries retain `publication_time_verified=false` and `verified_precutoff=false`. There are zero historically verified recoveries and no counterfactual repaired-data population claim. Current retrieval timestamps are retained without backdating. Exact identity, complete source terms, historical availability, fundamentals and market-context gates still apply.

The run takes actual read-only coverage snapshots before and after evidence review and rejects a change in semantic coverage fields (variable runtime performance telemetry is excluded from equality). It also rejects source hash mismatches, missing issuer/page tokens, duplicate queue source rows and an in-repository evidence destination. Successful execution and Python compilation validate the bounded workflow; no production data were changed.

Read-only coverage reports A **1,147**, B **2,148**, C–G **0** each, with content hash `68f70129b6a9d2b31e1ecb85314bae30cc7f2a06353a61b5b95349837cf23425`. The private summary records per-input hashes and measured sample counts. The rejected in-repository-output invocation was also checked explicitly. A first run rejected a Simca page-2 annotation because that PDF page is blank; the reviewed reference was corrected to PDF page 3 before the successful run.
