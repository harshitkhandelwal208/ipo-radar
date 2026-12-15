# Task 09C historical evidence recovery

Offline inspection found **zero recoverable missing cells or open dates** under conservative deterministic matching. Source files were unchanged; no network, training, live configuration changes, or promotion occurred.

Reproduce from the repository root:

```bash
.venv/bin/python scripts/recover_history_09c.py --output /tmp/task09c-history-new
```

The output directory must be new and outside the repository. The durable completed run is `$IPO_RADAR_CONFIG/experiments/task09c/history/` (default `~/.config/ipo-radar/experiments/task09c/history/`): directory 0700, files 0600. It was created through the script without overwriting an existing directory. Scratch verification runs also remain at `/tmp/task09c-history-final` and `/tmp/task09c-history-repeat`. It contains `summary.json`, source inventory, candidate cell proposals, conflicts, targeted acquisition queue, and a SHA-256 input/output manifest. All 75 input hashes were rechecked after execution. Row-level records remain private.

The audited source contains 2,787 India rows, including **1,223 missing open dates**. We inspected 59 local Chittorgarh HTML captures (56 detail parses, three rejected non-detail/layout pages), 12 NSE JSON files, and the 4,933-row pre-audit backup. HuggingFace, Kaggle and IPOscoop raw historical archive directories are absent. GMP files and test fixtures were excluded. NSE files contain recent bid/current data or an empty past-issues response; they supply no recoverable historical issue terms. None of the parsed publisher details matches a target event under the required exact normalized company name, market, and listing date. Every target has a backup counterpart, but the backup adds no missing fields and is not independent corroboration.

Only missing `open_date`, `close_date`, lot size, price bands, issue size and fresh issue percentage are considered. Matching retains all company-name tokens, normalizing punctuation and case only; no fuzzy name, listing-date-to-open-date substitution, date subtraction or guessed business-day offset is used. Conflicting peer values, disagreement in known issue prices, or invalid issue chronology reject a proposal. Existing values and outcomes are never replaced. The measured conflict count is zero within these matched fields and exact-match cohorts; this does not establish consistency among unmatched documents.

The original 09A manifest is pinned and its eligibility checksum verified. It reports 1,147 eligible and 1,595 excluded unique events; overlapping exclusion reasons include **1,179 missing open dates**, 1,179 missing market context, 465 missing core structure, 208 quarantined evidence, 33 ambiguous and one conflicting identity. These unique-event counts differ from the audited row counts and must not be subtracted directly. No candidate rebuild was performed because there are no proposals; demonstrated coverage gain is zero and eligibility remains unchanged.

The private acquisition queue contains **2,429 audited rows** needing at least one targeted field, prioritized with the 1,223 missing-open-date rows first. It preserves issuer, market, listing date, existing source URL, and precise missing fields, and requests official exchange issue notices/prospectuses with issue terms plus publication/retrieval evidence. It is a row-level acquisition list, not an independently reconciled event universe.

Historical first availability remains **unknown**. Any future archival proposal explicitly carries `first_available_utc=null` and `verified_precutoff=false`; neither file modification time nor local backup time establishes historical publication. Recovery of an issue date would improve structural coverage but would not by itself verify pre-cutoff availability or remove label, identity, index-context or other eligibility blockers.
