# Exchange and SEBI acquisition notes

Research note for Task 08G.4. Checked 14 December 2026. This records what the official discovery pages establish; it does not validate or call any live data endpoint.

## BSE public issues and bidding

SEBI's official curation list for securities-market data identifies BSE's [current and upcoming IPO page](https://www.bseindia.com/markets/PublicIssues/IPOIssues_new.aspx?id=1&Type=p), the [BSE SME public-issues page](https://www.bsesme.com/PublicIssues/SMEIPODRHP.aspx), and BSE's [IPO performance tracker](https://www.bseindia.com/publicissue.html). These are useful discovery links, including for issues on BSE SME. SEBI's own [investor FAQ](https://www.sebi.gov.in/sebi_data/docfiles/20612_t.html) says book-built issue bidding status is available on BSE/NSE on a consolidated basis and that bid data is available by investor category.

The legacy BSE [Bidding Details page](https://www.bseindia.com/markets/PublicIssues/Bidding_Details.aspx) is listed in the source inventory, but was not accessible to the web reader during this review. The official discovery pages and policy material do not expose a stable public API contract or document the request parameters, response schema, machine-readable update timestamp, polling cadence, or retention period for the underlying bid tables. Therefore fields such as issue identifiers, category-wise offered and bid quantities, and timestamps should be confirmed against a manually observed page response before implementation; do not infer an API schema from page names.

Historical limitation: I did not find an official bulk archive of per-day or intraday category bid/offer quantities in the BSE/SEBI discovery material reviewed. The pages establish issue and filing discovery, and SEBI describes the exchange bid-status display, but this is not evidence that historical D1/D2 snapshots are downloadable or retained. The historical availability window, whether completed issues retain snapshots, and whether SME bid detail is available in the same interface remain unknown. Treat BSE bid quantities as a potential live/manual source, not an established historical training source, until those points are checked directly.

## SEBI prospectus discovery

The current SEBI [Public Issues filings page](https://www.sebi.gov.in/filings/public-issues.html) separates **Draft Offer Documents filed with SEBI**, **Red Herring Documents filed with ROC**, **Final Offer Documents filed with ROC**, and **Other Documents**. The [SEBI filings index](https://www.sebi.gov.in/filings.html) links to this section. These are document listings, not structured IPO master records: company/title and publication date are discoverable, while offer terms and identifiers generally require reading the linked filing. The [SEBI FAQ](https://www.sebi.gov.in/sebi_data/faqfiles/may-2025/1747290561386.pdf#page=18) confirms that offer-document soft copies are made available on SEBI, issuer, merchant banker, and stock-exchange websites.

Prospectuses can support pre-issue verification of disclosed terms (for example, issue structure, price band, share quantities, and market lot where stated). They do not provide intraday subscription updates or historical category-wise bid/offer quantities. Treat publication date as filing/discovery metadata, not a bid-book observation time. SEBI's filing categories also distinguish draft filings from RHP/final prospectus filings; select the appropriate stage and document when reconciling a value.

## Acquisition implications and open checks

- BSE offers official discovery paths for exchange-listed IPOs and BSE SME, but machine access, endpoint stability, timestamp semantics, and redistribution terms were not established by this page-level review.
- Keep exchange bid observations exchange-scoped and preserve the source label. Do not add BSE and NSE quantities unless the selected views' consolidated/cumulative semantics and denominators are verified; the official FAQ's mention of consolidated display is not proof that a given table is exchange-only or combined.
- SEBI is a suitable source for statutory document discovery and manual/parsed term verification, not for live subscription ingestion.
- Still unknown: BSE bid endpoint and schema, stable issue key, update schedule and timestamp timezone, retention of completed-issue snapshots, historical category offer/bid quantities, SME coverage of the bid-details view, and applicable automated-use/redistribution terms for the particular data feed. Verify these from BSE's current official terms and observed page behavior before any automated acquisition.
