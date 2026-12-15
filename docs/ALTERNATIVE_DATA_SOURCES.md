# Official & Permitted Alternative Data Sources (Indian IPO Market)

Survey of official exchange, regulatory, and registrar data sources for Indian Mainboard (`IN_MAIN`) and SME (`IN_SME`) IPOs, evaluating open-source redistribution suitability, licensing, timestamp semantics, and live reliability without bypassing access controls or introducing paid/GMP dependencies.

## 1. NSE India Official Public Issue & Index Portals

- **Official URLs:**
  - Public issue web & JSON endpoints: `https://www.nseindia.com/market-data/all-upcoming-issues-ipo`, `https://www.nseindia.com/api/ipo-current-issue`, `https://www.nseindia.com/api/ipo-bid-details?symbol=<SYMBOL>`, `https://www.nseindia.com/api/public-past-issues`, `https://www.nseindia.com/api/all-upcoming-issues?category=ipo`.
  - Market index endpoint: `https://www.nseindia.com/api/allIndices` and Nifty Indices historical data (`https://www.niftyindices.com/reports/historical-data`).
- **Available Fields:** `symbol`, `companyName`, `series` (`EQ`/`SM`), `issueStartDate`, `issueEndDate`, `issuePrice` string (mainly `EQ`), and NSE-only exchange bid table (`noOfshareOffered`, `noOfSharesBid`, `noOfTime`, cumulative/by category).
- **Timestamp Semantics:** `/api/ipo-bid-details` emits `updateTime` (`"Updated as on DD-Mon-YYYY HH:MM:SS hrs"`, `Asia/Kolkata` IST). `/api/ipo-current-issue` carries no timestamp (`source_timestamp = None`).
- **Update Frequency & History:** Intraday updates roughly half-hourly/hourly during `10:00–17:00 IST` bidding windows; past-issue archive lacks per-day `D1`/`D2` progression and historical SME category splits.
- **Access & Usage Restrictions:** Public web endpoints require cookie-primed browser-like HTTP sessions and respect for rate limits (`min_interval_seconds`). NSE India Terms of Use and NSE Data & Analytics policies prohibit automated scraping for commercial redistribution or republishing exchange feeds without a vendor agreement.
- **Open-Source Suitability:** Acceptable as a **user-run local client fetcher** in open-source tooling (users fetch data directly for personal/research use without committing raw payloads or redistributed feeds to the repository).

## 2. BSE India Official Public Issue & BSE SME Portals

- **Official URLs:**
  - `https://www.bseindia.com/publicissue.html`
  - `https://www.bseindia.com/markets/PublicIssues/IPOIssues_new.aspx`
  - `https://www.bseindia.com/markets/PublicIssues/Bidding_Details.aspx`
  - Associated BSE XHR endpoints (`api.bseindia.com`) served to browser sessions.
- **Available Fields:** Active/upcoming/past Mainboard and **BSE SME** issues (`Govindah Nutrition`-class BSE-only SMEs invisible to NSE), BSE category bid quantities & offered quantities, issue open/close dates, issue price band, and BSE issue metadata.
- **Timestamp Semantics:** Exchange page/footer update timestamps in IST (varies by ASPX/XHR view; no guaranteed machine-readable ISO-8601 contract).
- **Historical Availability:** Limited live lookback window; lacks bulk historical CSV downloads of daily `D1`/`D2` consolidated books.
- **Access, Restrictions & Reliability:** No official public REST API; endpoints require valid `Referer` headers and often sit behind anti-bot CDN checks (`403`/challenge risk under automated polling). BSE website Terms & Conditions disallow automated extraction and unauthorized redistribution.
- **Open-Source Suitability:** Viable only as an optional local adapter if HTML/XHR layout & anti-bot behavior stay stable without bypassing controls; **must not** be queried with circumvention techniques. Importantly, summing standalone NSE + standalone BSE bids introduces double-counting risk if ASBA/UPI consolidated exchange demand notices are already reflected, or fails when offered-share denominators differ — semantic verification against statutory totals is mandatory before any arithmetic combination.

## 3. SEBI Statutory Public Filings (DRHP / RHP / Basis Notices)

- **Official URL:** `https://www.sebi.gov.in/sebiweb/home/HomeAction.do?doListing=yes&sid=3&smid=10` (Public Issues / Offer Documents; note legacy EDIFAR portal is retired).
- **Available Fields:** Statutory offer size (`issue_size_m`), equity share face value, price band addendum announcements (`price_low`, `price_high`), market lot (`lot_size`), fresh issue vs OFS share counts (`fresh_issue_pct`, `ofs_pct`), anchor allocation vs net QIB offer (`qib_offered`), and tentative listing dates.
- **Timestamp Semantics:** Filing/publication date (static pre-open prospectus metadata; zero intraday subscription ticks).
- **Access & Open-Source Suitability:** Public regulatory filings readable without paywalls. Suitable for statutory verification of pre-open structural parameters (especially when NSE APIs return `None` for `lot_size` and `issue_size_m`), though PDF parsing adds engineering complexity and is unnecessary while prospectus HTML sources are healthy.

## 4. Registrars to an Issue (KFintech / Link Intime — MUFG Intime)

- **Official URLs:**
  - KFintech IPO Status (`https://ris.kfintech.com`)
  - Link Intime / MUFG Intime Public Issues (`https://linkintime.co.in` / `https://in.mpms.mufg.com`)
- **Available Fields:** Post-close allotment status, Basis of Allotment documents, and finalized application/share reconciliations.
- **Timestamp Semantics & Role:** Post-close statutory reconciliation (`allotment_date+`); **no** real-time `day1`/`day2`/`close` live subscription feeds.
- **Open-Source Suitability:** Useful solely for post-hoc outcome verification / ground-truth audits, **not** for live intraday forecasting.

## 5. Summary Suitability Comparison

| Source | Live Pre-Close Sub? | Consolidated `NSE+BSE`? | SME Coverage | Structural Fields (`lot`, `size`, `fresh%`) | Open-Source Redistribution Safe? | Status in IPO Radar |
|---|---|---|---|---|---|---|
| **NSE Portal/API** | Yes (NSE-only) | **No** (NSE book + anchor denom differences) | Partial (`SM` lacks price & splits) | **No** (`None` on open) | User-fetched locally only | Active Primary Adapter (`HEALTHY`) |
| **BSE Portal/ASPX** | Manual/XHR only | BSE-only | **Yes (BSE SME)** | Partial | User-fetched locally only; anti-bot risk | Proposed optional adapter (not wired) |
| **SEBI RHP/DRHP** | **No** | N/A | Yes (Prospectus PDFs) | **Yes** | Public regulatory documents | Reference for pre-open audits |
| **RTA (KFintech/LinkIntime)** | **No** (Allotment only) | Post-close Basis of Allotment | Yes | Basis only | Public portal query | Out-of-scope for live bidding |
| **Chittorgarh** | Yes (aggregated) | **Yes** (matches training set) | Yes (`Main` + `BSE/NSE SME`) | **Yes** | Third-party aggregator (no repo caching) | Active Consolidated Adapter (currently `STALE`) |
