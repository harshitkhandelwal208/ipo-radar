# Task 09D — Independent acquisition and coverage

The [NSE service](TASK_09D_NSE.md) records subscription observations independently of forecasting. The [financial extractor](TASK_09D_FINANCIALS.md) captured three annual periods per issuer from two privately staged filings. These samples have no verified historical publication time.

## Historical acquisition

Screening audited Indian issues for missing opening date, known listing-open outcome, positive issue size and positive lot size gives 848 SME records and zero Mainboard records. Of those 848, 847 also lack a closing date and all lack price bands. A recovered opening date alone cannot establish forecast eligibility.

The [Kay Cee Energy sample](SME_DATE_SAMPLE.md) documents an issue window supported by an exchange-hosted filing.

### Simca Advertising Limited — candidate with a quantity conflict

The [NSE-hosted red herring prospectus](https://nsearchives.nseindia.com/emerge/corporates/content/SimcaAdvertisingLimited_RHP.pdf) identifies the issuer and May 8, 2026 public opening. The [SMC Global annual report on NSE](https://nsearchives.nseindia.com/annual_reports/AR_29339_SMCGLOBAL_2025_2026_A_18009492_04062026164800.pdf#page=125) shows May 8–12 bidding, May 15 listing, a ₹174–183 band, and ₹58.04 crore issue size. The audited May 15 row records ₹580.4 million and a ₹183 issue price. Its lot field contains 1,200 versus the report's 600 shares per lot. Keep this candidate under review until lot and minimum application quantities are reconciled.

Both examples are retrospective. Preserve source timing uncertainty and keep the original dataset unchanged. No training population increase is claimed.
