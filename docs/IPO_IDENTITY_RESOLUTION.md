# Task 09A.2 — IPO Identity Resolution Specification (`IPO_IDENTITY_RESOLUTION.md`)

> **Module:** `src/ipo_radar/data/exchange_native/identity.py`  
> **Contracts:** `src/ipo_radar/data/exchange_native/contracts.py` (`CanonicalIPOIdentity`, `QuarantineRecord`, `IDENTITY_STATES`, `ensure_aware_utc`)  
> **Reused Helpers:** `ipo_radar.live.keys` (`company_key`, `same_company`), `ipo_radar.data.india` (`_name_related`)

---

## 1. Design Principles & Separated Identity Layers

Legacy feeds collapsed issuer, security, and offering event into a single heuristic string (`ipo_id`) derived primarily from stripped company names (`company_key`). That conflation caused split identities on minor spelling changes (`zetwerk manufacturing business` vs `zetwerk manufacturing businesses`), missed cross-source links when exchanges used non-obvious tickers (`PRISMOYO` vs `Oravel Stays`), and risked false merges across distinct offerings or reused symbols.

[`reconcile_identities`](../src/ipo_radar/data/exchange_native/identity.py) enforces strict separation across four identity concepts on [`CanonicalIPOIdentity`](../src/ipo_radar/data/exchange_native/contracts.py):

| Field | Scope | Purpose & Lifecycle |
| :--- | :--- | :--- |
| `issuer_id` | Legal company entity | Stable across multiple offerings (IPO, FPO, withdrawn & relisted). Anchored by `CIN` -> `ISIN` + canonical slug -> earliest event + symbol anchor. |
| `security_id` | Tradable instrument | Anchored by `ISIN` (`sec:isin:<ISIN>`) when known; falls back to `sec:bse:<code >`, `sec:nse:<symbol>:<market>:<hash>`, or `sec:unverified:<slug>:<hash>`. |
| `event_id` | Single offering window | Uniquely identifies one IPO/FPO/withdrawn event (`evt:<YYYYMMDD\|undated>:<issue\|withdrawn>:<hash>`). Multiple offerings > 45 days apart (or post-listing FPOs) share `issuer_id` and get distinct `event_id`s. |
| `exchange_issue_ids` | Exchange-scoped keys | Explicit mapping preserving `NSE_SYMBOL`, `NSE_ISSUE_ID`, `BSE_CODE`, and `BSE_ISSUE_ID`, alongside `exchanges` (`("BSE", "NSE")`, `("BSE",)`, `("NSE",)`). |

Company name alone is **never** treated as a sufficient verified identity key.

---

## 2. Deterministic Matching Priority

Inputs are normalized and sorted deterministically prior to graph construction so reconciliation outputs and `summary["content_hash"]` are invariant to input record order.

1. **Tier 1 — Instrument / Legal Entity Identifiers (`ISIN`, `CIN`):**
   - Exact `ISIN` match within the same offering window (`<= 45` days, or marked `postponed`) -> `verified`.
   - Exact `CIN` match within a compatible offering window -> `verified`.
2. **Tier 2 — Exchange-Scoped Issue Identifiers:**
   - `(NSE, nse_issue_id)` or `(BSE, bse_issue_id)` exact match -> `verified`.
   - `(BSE, bse_code)` + compatible issue window (`open_date` or `listing_date` alignment, or flagged postponement) -> `verified`.
   - `(NSE, nse_symbol)` + compatible issue window -> `verified`.
   - Symbols appearing across `> 45` days with different issuers/ISINs are kept completely separate (no shared `issuer_id`, `security_id`, or `event_id`) and flagged with `reused_symbol_detected=True`.
3. **Tier 3 — Documented Alias Map (`known_aliases`):**
   - Explicit curated aliases (e.g., `OYO` / `PRISMOYO` <-> `Oravel Stays Limited`, `Zetwerk` <-> `Zetwerk Manufacturing Businesses Limited`) **with** compatible `open_date`/`close_date`/`listing_date` and compatible `market` (`IN_MAIN` vs `IN_SME`).
   - Resolves to `verified` (`documented_alias_with_id`) when the alias supplies a corroborating identifier (`isin`, `cin`, `nse_symbol`, `bse_code`) matching the cluster, or `candidate` (`documented_alias`) when name-only.
4. **Tier 4 — Exact Normalized Legal Name (`normalize_legal_name` / `company_key`) + Compatible Dates & Market:**
   - Strips legal-form suffixes (`Limited`, `Ltd`, `Pvt`, `Private`, `LLP`, `Inc`, `Corp`) and offering markers (`IPO`, `FPO`, `Withdrawn`).
   - Requires compatible dates and compatible market (`IN_MAIN` vs `IN_SME`), plus no 1-to-many collision across distinct Tier 1–3 target clusters.
   - Resolves to `candidate` unless backed by an immutable `ISIN`/`CIN` on an unconflicted cluster; never promotes un-ID'd name matches to `verified`.
5. **Tier 5 — Fuzzy / Morphological / Prefix Name (`core_brand_key`, `same_company`, `_name_related`):**
   - Handles minor pluralization/descriptor drift (`Business` vs `Businesses`, `Tech` vs `Technologies`) or truncated legacy names (`...`) on compatible dates and markets.
   - Always resolves to `ambiguous` (never silently `verified`).
   - Undated fuzzy pairs or 1-to-many name collisions remain unmerged in `ambiguous` and emit a `QuarantineRecord` on multi-target collision.

---

## 3. Resolution States & Quarantine Semantics

Every reconciled cluster receives a state from `IDENTITY_STATES`:

- **`verified`**: Linked via Tier 1 (`ISIN`/`CIN`), Tier 2 (`exchange_issue_id`, `bse_code + window`, `nse_symbol + window`), Tier 3 (`documented_alias_with_id`), exact Tier 4 backed by `ISIN`/`CIN`, or a single dated record carrying an authoritative exchange/instrument ID.
- **`candidate`**: Exact `normalized_legal_name` / `company_key` + compatible dates without corroborating `ISIN`/`CIN`, name-only documented alias + dates, or single dated record lacking exchange/instrument IDs.
- **`ambiguous`**: Fuzzy/morphological/prefix match without corroborating ID, undated fuzzy match, or 1-to-many name collision. Excluded from clean verified training sets.
- **`conflicting`**: Cluster shares an anchor key (`ISIN`, `nse_symbol + window`, `bse_code`, or `name + date`) while disagreeing on `ISIN`, `market`, `nse_symbol`, `bse_code`, or non-postponed `open_date`/`listing_date`. Collapses conflicting rows into one identity (preventing duplicate training rows) and emits an explicit `QuarantineRecord`.
- **`quarantined`**: Explicit upstream quarantine flag on input record; emits `QuarantineRecord`.
- **`unmatched`**: Single record lacking both authoritative identifiers and dates.

---

## 4. Edge-Case Handling & Point-in-Time (`as_of_utc`) Safety

- **Dual-listed Mainboard (`NSE` + `BSE`) & Duplicate Prevention:** Records from NSE, BSE, and secondary aggregators collapse into one `CanonicalIPOIdentity` (`exchanges=("BSE", "NSE")`), guaranteeing `unique_event_count == resolved_identity_count`.
- **Single-Exchange SMEs:** BSE-only SMEs (e.g., `Govindah Nutrition`, `market="IN_SME"`, `exchanges=("BSE",)`) and NSE-only SMEs (`exchanges=("NSE",)`) preserve exact single-exchange scope without fabricating cross-exchange symbols.
- **Postponed IPOs vs. Multiple Events vs. Withdrawn & Relisted:**
  - Same `ISIN`/issue ID within `<= 45` days with postponement metadata (`status="postponed"` / `is_postponed=True`) collapses into one event using the revised schedule and retains prior dates in `evidence["schedule_history"]`.
  - Offerings separated by `> 45` days, post-listing FPOs (`open_date > prior listing_date`), or `withdrawn` -> `listed` relistings remain distinct `event_id`s under one `issuer_id`.
- **Point-in-Time Filtering (`as_of_utc`):** `as_of_utc` and all `available_at_utc` / `decision_timestamp` values are validated via `ensure_aware_utc` (rejecting naive timestamps). Records and alias corrections with `available_at_utc > as_of_utc` are strictly excluded so future alias edits cannot retroactively alter historical cutoffs.
