"""India IPOs (main board + SME): HuggingFace Indian_IPO_datasets as the anchor, Kaggle sources to fill gaps.

Sources
- HF `sohomghosh/Indian_IPO_datasets` (licence CC BY-NC-SA 4.0, personal non-commercial use only). Its IPO
  sheets come from chittorgarh.com. Files were downloaded once into data/raw/hf_indian_ipo/. Nothing is scraped here.
  Historical GMP files in local private downloads are not ingested or downloaded.
- Kaggle datasets listed in docs/data_sources/kaggle.md, read by india_sources.py from data/raw/kaggle/.

Linking records (one record per source row) into IPOs
  1. Two records link only if their listing dates differ by at most 1 day AND (normalised name equal OR
     NSE symbol equal, both non-empty).
  2. A link is kept only if each record has exactly one candidate in the other source (1:1).
  3. Links are merged by union-find, and an IPO may hold at most one record per source label.
  Unlinked records stay separate and are only used if they can stand alone (see universe rules).

Resolving fields of one IPO
  - Values from all linked records are compared pairwise. Subscriptions agree within 1% (relative),
    prices and issue amounts within 0.5% (relative), fresh-issue share within 0.5 percentage
    points, and dates, lot size, exchange and market must be equal.
  - If every pair agrees, the value from the highest-priority source is used (HF first).
  - If any pair disagrees, the field is NaN. Nothing is picked silently. Counts go to the stats.
  - A field with a single source is kept as it is. The stats count those too.
  - HF-only fields (price band, offer-for-sale share, day-wise subscriptions, financial ratios) are taken from HF.
  Targets (list_*_gain_pct) are computed from resolved listing prices and the resolved issue price.
  The karanammithul/amansingh2116 "List Price" column is not used: it matches no listing-day field.

Universe
  Listing date within [START, as_of]. Rows with no listing date, an unknown market, or a listing date after
  as_of are excluded and counted. Upcoming IPOs are not history, so they are excluded.

Other rules
  - HF subscription and target rules are unchanged from the first build. SME category values at close
    are the last day with a total. Mainline category values at close come only from Kaggle.
  - Subscription cells above MAX_MULTIPLE are share counts and become NaN.
  - A listing-day bar whose open or close lies outside its high-low range has its high and low targets blanked.
  - Gains below -100% are impossible and are blanked.

Run `python -m ipo_radar.data.india` to write data/processed/india.parquet and print coverage.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from ipo_radar import config
from ipo_radar.data import india_sources as KS
from ipo_radar.data import label_audit as LA
from ipo_radar.errors import SourceError
from ipo_radar.schema import ALL_COLS, CONTEXT_COLS, DATE_COLS, ID_COLS, SUB_DAY_COLS

HF_REPO = "sohomghosh/Indian_IPO_datasets"
HF_URL = f"https://huggingface.co/datasets/{HF_REPO}"
RAW_DIR = config.RAW / "hf_indian_ipo"
KAGGLE_DIR = config.RAW / "kaggle"
OUT_PARQUET = config.PROCESSED / "india.parquet"
MAIN_FILE = "ipo_mainline_final_data_v18.xlsx"
SME_FILE = "SME_data_final_v11.xlsx"
MAX_MULTIPLE = 10_000.0          # above this a subscription cell is a share count, not a multiple
N_DAYS = 11                      # SME sheet has up to 11 subscription days
START = pd.Timestamp("2009-01-01")   # HF history starts 2009; earlier Kaggle rows are not used

EXCHANGE_PRIORITY = LA.EXCHANGE_PRIORITY
PRICE_FIELDS = ("px_open", "px_high", "px_low", "px_close")
REL_TOL = {"issue_price": 0.005, "issue_cr": 0.005, "px_open": 0.005, "px_high": 0.005, "px_low": 0.005,
           "px_close": 0.005}
SUB_FIELDS = ["sub_qib", "sub_nii", "sub_snii", "sub_bnii", "sub_retail", "sub_employee", "sub_shareholder",
              "sub_total"]
REL_TOL.update({f: 0.01 for f in SUB_FIELDS})
ABS_TOL = {"fresh_pct": 0.5}
EXACT_FIELDS = ["listing", "open_dt", "close_dt", "exchange", "lot", "market"]
RESOLVED = list(REL_TOL) + list(ABS_TOL) + EXACT_FIELDS
HF_ONLY = ["company", "sector", "price_low", "price_high", "ofs_pct", "pat_margin_pct", "is_loss_making",
           "ipo_id"] + SUB_DAY_COLS
EXTRA = HF_ONLY
RANK = {"hf": 0, "rohan": 1, "rohan_main": 2, "aman": 3, "aman_sme": 4, "karan": 5, "warcoder": 6,
        "thabresh": 7, "balabaskar": 8, "rimarusama": 9, "nikhil": 10}
REQUIRED_MAIN = ["mapping_key", "Company Name", "Issuer Company", "NSE_symbol", "Open Date", "Close Date",
                 "Listing Date", "Final_Issue_Price", "Price Band", "Issue Size (Rs Cr.)", "Lot Size",
                 "NSE_Open", "NSE_High", "NSE_Low", "NSE_Last_Trade", "Total_subscriptions",
                 "Fresh Issue", "Offer for Sale", "Total Issue Size", "Sector", "Exchange"]
REQUIRED_SME = ["mapping_key", "Company Name", "Issuer Company", "NSE_symbol", "Listing Date", "Close Date",
                "Final_Issue_Price", "Price Band", "Total Issue Size", "Open", "High", "Low", "Last_Trade",
                "Fresh Issue", "Offer for Sale", "Sector", "day_1_date"]


@dataclass
class IndiaBuildResult:
    frame: pd.DataFrame
    audit: pd.DataFrame
    quarantine: pd.DataFrame
    stats: dict[str, int]


# ---- HF parsing helpers ---------------------------------------------------------------------------
def _crore(text: object) -> float | None:
    """'... aggregating up to 1,202.34 Cr)' -> 1202.34. '[.]' or no figure means unknown."""
    m = re.search(r"aggregating up to ([\d,]+(?:\.\d+)?) Cr", str(text))
    return float(m.group(1).replace(",", "")) if m else None


def _shares(text: object) -> float | None:
    """'18,326,227 shares (...)' -> 18326227. '[.] shares' is unknown."""
    m = re.match(r"\s*([\d,]+) shares", str(text))
    return float(m.group(1).replace(",", "")) if m else None


def _band(text: object) -> tuple[float | None, float | None]:
    m = re.search(r"([\d,]+(?:\.\d+)?) to ([\d,]+(?:\.\d+)?)", str(text))
    if not m:
        return None, None
    return float(m.group(1).replace(",", "")), float(m.group(2).replace(",", ""))


def _date(s: pd.Series) -> pd.Series:
    """HF date strings ('Dec 29, 2022', 'Thursday, July 7, 2022'). Unparseable -> NaT."""
    cleaned = s.astype("string").str.replace(r"^[A-Za-z]+, (?=[A-Za-z]+ \d)", "", regex=True)
    return pd.to_datetime(cleaned, format="mixed", errors="coerce")


def _read(path: Path, sheet: str | int = 0) -> pd.DataFrame:
    if not path.exists():
        raise SourceError(f"India IPO file missing: {path}. Download the HuggingFace dataset first (docs/data_sources/india.md).")
    try:
        return pd.read_excel(path, sheet_name=sheet)
    except Exception as exc:  # corrupt or non-xlsx download
        raise SourceError(f"could not read {path}: {exc}") from exc


def _check(df: pd.DataFrame, required: list[str], label: str) -> None:
    if df.empty:
        raise SourceError(f"India IPO file {label}: no rows")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SourceError(f"India IPO file {label}: layout changed, missing columns {missing}")


def _clean_multiple(s: pd.Series, stats: dict[str, int]) -> pd.Series:
    """HF subscription multiples. Values above MAX_MULTIPLE are share counts and become NaN (counted)."""
    v = KS.num(s)
    bad = v > MAX_MULTIPLE
    stats["hf_share_count_cells_blanked"] = stats.get("hf_share_count_cells_blanked", 0) + int(bad.sum())
    return v.mask(bad | (v < 0))


def _day_frame(df: pd.DataFrame, stats: dict[str, int]) -> dict[tuple[int, str], pd.Series]:
    out: dict[tuple[int, str], pd.Series] = {}
    for d in range(1, N_DAYS + 1):
        for cat in ("qib", "nii", "retail", "total", "emp"):
            col = f"day_{d}_{cat}"
            if col in df.columns:
                out[(d, cat)] = _clean_multiple(df[col], stats)
    return out


def _last_day_index(day: dict[tuple[int, str], pd.Series], index: pd.Index) -> pd.Series:
    """Highest day number with a total, per row (NaN when no day has a total)."""
    no = pd.Series(np.nan, index=index, dtype="float64")
    for d in range(1, N_DAYS + 1):
        s = day.get((d, "total"))
        if s is not None:
            no = no.where(~s.notna(), float(d))
    return no


def _value_on_day(day: dict[tuple[int, str], pd.Series], cat: str, day_no: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=day_no.index, dtype="float64")
    for d in range(1, N_DAYS + 1):
        s = day.get((d, cat))
        if s is not None:
            out = out.where(day_no != d, s)
    return out


def _hf_records(raw: Path, market: str, stats: dict[str, int]) -> pd.DataFrame:
    """HF rows of one market as canonical records plus the HF-only extras."""
    if market == "IN_MAIN":
        df = _read(raw / MAIN_FILE, "data_ordered")
        _check(df, REQUIRED_MAIN, MAIN_FILE)
    else:
        df = _read(raw / SME_FILE, "data_ordered")
        _check(df, REQUIRED_SME, SME_FILE)
    fname = MAIN_FILE if market == "IN_MAIN" else SME_FILE

    rec = pd.DataFrame(index=df.index, columns=KS.CANON + EXTRA, dtype="object")
    rec["src"] = "hf"
    rec["url"] = f"{HF_URL}/blob/main/{fname}"
    company = df["Company Name"].astype("string")
    issuer = df["Issuer Company"].astype("string").str.replace(" IPO", "", regex=False)
    rec["name"] = company.where(company.notna(), issuer)
    rec["nkey"] = rec["name"].map(KS.name_key)
    rec["sym"] = df["NSE_symbol"].fillna("").astype(str).str.upper().str.strip()
    rec["market"] = market
    rec["company"] = rec["name"]
    rec["sector"] = df["Sector"]
    rec["listing"] = _date(df["Listing Date"])
    rec["close_dt"] = _date(df["Close Date"])
    rec["issue_price"] = KS.price(df["Final_Issue_Price"])
    band = df["Price Band"].map(_band)
    low = pd.Series([b[0] for b in band], index=df.index, dtype="float64")
    high = pd.Series([b[1] for b in band], index=df.index, dtype="float64")
    rec["price_low"], rec["price_high"] = low, high
    if market == "IN_MAIN":
        rec["open_dt"] = _date(df["Open Date"])
        rec["issue_cr"] = KS.num(df["Issue Size (Rs Cr.)"])
        lot = KS.num(df["Lot Size"])
        rec["lot"] = lot.where(lot > 0)
        rec["exchange"] = KS.exchange_norm(df["Exchange"])
    else:
        rec["open_dt"] = _date(df["day_1_date"])
        rec["issue_cr"] = df["Total Issue Size"].map(_crore).astype("float64")
        rec["exchange"] = None
    fresh = df["Fresh Issue"].map(_shares).astype("float64")
    ofs = df["Offer for Sale"].map(_shares).astype("float64")
    total = df["Total Issue Size"].map(_shares).astype("float64")
    rec["fresh_pct"] = (fresh / total * 100).where(fresh.notna() & (total > 0))
    rec["ofs_pct"] = (ofs / total * 100).where(ofs.notna() & (total > 0))

    if market == "IN_MAIN":
        rec["sub_total"] = _clean_multiple(df["Total_subscriptions"], stats)
        day = _day_frame(df, stats)
        for d in (1, 2, 3):
            for cat in ("qib", "nii", "retail", "total"):
                if (d, cat) in day:
                    rec[f"sub_{cat}_d{d}"] = day[(d, cat)]
        px = {"px_open": "NSE_Open", "px_high": "NSE_High", "px_low": "NSE_Low", "px_close": "NSE_Last_Trade"}
        for k, col in px.items():
            rec[k] = KS.price(df[col])
        rec["px_exchange"] = "NSE"
    else:
        day = _day_frame(df, stats)
        day_no = _last_day_index(day, df.index)
        rec["sub_total"] = _value_on_day(day, "total", day_no)
        rec["sub_qib"] = _value_on_day(day, "qib", day_no)
        rec["sub_nii"] = _value_on_day(day, "nii", day_no)
        rec["sub_retail"] = _value_on_day(day, "retail", day_no)
        rec["sub_employee"] = _value_on_day(day, "emp", day_no)
        for d in (1, 2, 3):
            for cat in ("qib", "nii", "retail", "total"):
                if (d, cat) in day:
                    rec[f"sub_{cat}_d{d}"] = day[(d, cat)]
        px = {"px_open": "Open", "px_high": "High", "px_low": "Low", "px_close": "Last_Trade"}
        for k, col in px.items():
            rec[k] = KS.price(df[col])
        rec["px_exchange"] = ""
    rec["ipo_id"] = market + ":" + df["mapping_key"].astype("Int64").astype("string")
    return rec


# ---- record linking ----------------------------------------------------------------------------------
def _name_related(a: str, b: str) -> bool:
    """Exact normalised name, or one name's tokens are the leading tokens of the other ('l t finance' and
    'l t finance holdings'). The prefix form needs at least two tokens and is only used on the same date."""
    if a == b:
        return a != ""
    ta, tb = a.split(), b.split()
    if len(ta) > len(tb):
        ta, tb = tb, ta
    return len(ta) >= 2 and tb[:len(ta)] == ta


def _link(rec: pd.DataFrame) -> np.ndarray:
    """Entity id per record: union of 1:1 links (date within 1 day, name or symbol, distinct sources)."""
    n = len(rec)
    src = rec["src"].to_numpy(object)
    nkey = rec["nkey"].to_numpy(object)
    sym = rec["sym"].to_numpy(object)
    listing = rec["listing"].tolist()
    by_day: dict[pd.Timestamp, list[int]] = {}
    for i, d in enumerate(listing):
        if pd.notna(d):
            by_day.setdefault(pd.Timestamp(d).normalize(), []).append(i)
    cand: list[list[tuple[int, int, bool]]] = [[] for _ in range(n)]
    for i, d in enumerate(listing):
        if pd.isna(d):
            continue
        base = pd.Timestamp(d).normalize()
        for off in (-1, 0, 1):
            for j in by_day.get(base + pd.Timedelta(days=off), []):
                if j == i or src[j] == src[i]:
                    continue
                name_ok = _name_related(nkey[i], nkey[j]) and (off == 0 or nkey[i] == nkey[j])
                sym_ok = sym[i] != "" and sym[i] == sym[j]
                if name_ok or sym_ok:
                    cand[i].append((j, abs(off), name_ok))
    count: list[dict[str, int]] = [{} for _ in range(n)]
    for i in range(n):
        for j, _, _ in cand[i]:
            count[i][src[j]] = count[i].get(src[j], 0) + 1
    links = []
    for i in range(n):
        for j, delta, name_ok in cand[i]:
            if i < j and count[i][src[j]] == 1 and count[j][src[i]] == 1:
                links.append((delta, 0 if name_ok else 1, i, j))
    links.sort()
    parent = list(range(n))
    members: list[set[str]] = [{src[i]} for i in range(n)]
    lo = [pd.Timestamp(d) if pd.notna(d) else None for d in listing]
    hi = list(lo)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, _, i, j in links:
        ri, rj = find(i), find(j)
        if ri == rj or members[ri] & members[rj]:
            continue
        # Links chain, so an IPO's records must all fall within one day of each other.
        if max(hi[ri], hi[rj]) - min(lo[ri], lo[rj]) > pd.Timedelta(days=1):
            continue
        parent[rj] = ri
        members[ri] |= members[rj]
        lo[ri] = min(lo[ri], lo[rj])
        hi[ri] = max(hi[ri], hi[rj])
    return np.array([find(i) for i in range(n)])


# ---- resolution ----------------------------------------------------------------------------------------
def _isnull(v: object) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NaT or v is pd.NA


def _agree(field: str, a: object, b: object) -> bool:
    if field in EXACT_FIELDS:
        return a == b
    if field in ABS_TOL:
        return abs(float(a) - float(b)) <= ABS_TOL[field]
    a, b = float(a), float(b)
    scale = max(abs(a), abs(b))
    return scale == 0 or abs(a - b) <= REL_TOL[field] * scale


def _resolve_checked(
    field: str,
    vals: list[tuple[str, object]],
    stats: dict[str, dict[str, int]],
) -> tuple[object, bool, list[tuple[str, object]]]:
    clean = [(s, v) for s, v in vals if not _isnull(v)]
    if not clean:
        return None, False, []
    st = stats.setdefault(field, {"single": 0, "overlap": 0, "disagree": 0})
    if len(clean) == 1:
        st["single"] += 1
        return clean[0][1], False, clean
    st["overlap"] += 1
    if all(_agree(field, a[1], b[1]) for a, b in combinations(clean, 2)):
        return clean[0][1], False, clean
    st["disagree"] += 1
    return None, True, clean


def _resolve_value(field: str, vals: list[tuple[str, object]], stats: dict[str, dict[str, int]]) -> object:
    val, _, _ = _resolve_checked(field, vals, stats)
    return val


def _format_candidates(triples: list[tuple[str, str, object]]) -> list[dict[str, object]]:
    return [{"source": s, "px_exchange": ex or "unknown", "value": float(v)} for s, ex, v in triples]


def _resolve_price_field(
    field: str,
    triples: list[tuple[str, str, object]],
    issue_exchange: object,
    exchange_disputed: bool,
    fstats: dict[str, dict[str, int]],
    stats: dict[str, int],
) -> tuple[object, str, bool, str, list[dict[str, object]], int]:
    """Resolve a listing price using explicit exchange priority before pairwise source agreement."""
    clean: list[tuple[str, str, float]] = []
    for src_name, px_ex, val in triples:
        if _isnull(val):
            continue
        fval = float(val)
        if fval <= 0.0:
            continue
        toks = LA.normalize_exchange_tokens(px_ex)
        clean.append((src_name, toks[0] if toks else "", fval))

    if not clean:
        sel_ex, _ = LA.select_primary_exchange(issue_exchange)
        return None, sel_ex, False, "", [], 0

    candidates = _format_candidates(clean)
    if exchange_disputed and len(clean) > 1:
        distinct_ex = {ex for _, ex, _ in clean if ex}
        disagrees = not all(_agree(field, a[2], b[2]) for a, b in combinations(clean, 2))
        if len(distinct_ex) > 1 or disagrees:
            st = fstats.setdefault(field, {"single": 0, "overlap": 0, "disagree": 0})
            st["overlap"] += 1
            st["disagree"] += 1
            return None, "", True, "exchange_conflict", candidates, len(clean)

    sel_ex, sel_reason = LA.select_primary_exchange(issue_exchange, [ex for _, ex, _ in clean if ex])
    if sel_reason == "exchange_conflict":
        st = fstats.setdefault(field, {"single": 0, "overlap": 0, "disagree": 0})
        st["overlap"] += 1
        st["disagree"] += 1
        return None, "", True, "exchange_conflict", candidates, len(clean)

    if sel_ex:
        has_primary_tagged = any(ex == sel_ex for _, ex, _ in clean)
        other_tagged = [(s, ex, v) for s, ex, v in clean if ex and ex != sel_ex]
        matching_or_unlabelled = [(s, v) for s, ex, v in clean if ex == sel_ex or ex == ""]
        if has_primary_tagged:
            if other_tagged:
                stats["secondary_exchange_price_excluded"] = (
                    stats.get("secondary_exchange_price_excluded", 0) + len(other_tagged)
                )
            val, disputed, used = _resolve_checked(field, matching_or_unlabelled, fstats)
            if disputed:
                return None, sel_ex, True, "price_conflict", candidates, len(used)
            return val, sel_ex, False, "resolved", candidates, len(used)
        if matching_or_unlabelled:
            if other_tagged:
                # Ambiguity between an explicit non-primary exchange quote and an unlabelled feed.
                val, disputed, used = _resolve_checked(field, [(s, v) for s, _, v in clean], fstats)
                if disputed:
                    return None, sel_ex, True, "exchange_conflict", candidates, len(clean)
                return val, sel_ex, False, "resolved", candidates, len(used)
            val, disputed, used = _resolve_checked(field, matching_or_unlabelled, fstats)
            if disputed:
                return None, sel_ex, True, "price_conflict", candidates, len(used)
            return val, sel_ex, False, "resolved", candidates, len(used)
        # Only secondary-exchange tagged quotes exist (for example BSE-only quotes on a dual-listed issue).
        fallback_ex = other_tagged[0][1]
        val, disputed, used = _resolve_checked(field, [(s, v) for s, _, v in other_tagged], fstats)
        if disputed:
            return None, fallback_ex, True, "price_conflict", candidates, len(used)
        return val, f"{fallback_ex}_fallback", False, "secondary_exchange_fallback", candidates, len(used)

    val, disputed, used = _resolve_checked(field, [(s, v) for s, _, v in clean], fstats)
    if disputed:
        return None, "", True, "price_conflict", candidates, len(used)
    return val, "", False, "resolved", candidates, len(used)


def _drop_exact_duplicates(kg: pd.DataFrame, stats: dict[str, int]) -> pd.DataFrame:
    """Repeated rows within one Kaggle source (amansingh2116 repeats IPOs across scraped pages) are dropped.
    Only rows identical in every canonical value count as repeats; same-name rows that differ are kept."""
    keys = [c for c in KS.CANON if c != "url"]
    before = len(kg)
    kg = kg.drop_duplicates(subset=keys, keep="first").reset_index(drop=True)
    stats["kaggle_exact_duplicate_rows_dropped"] = before - len(kg)
    return kg


def _entity_frame(rec: pd.DataFrame, ent: np.ndarray, as_of: date, stats: dict[str, int]) -> pd.DataFrame:
    """One row per IPO with resolved fields, before the target and range checks."""
    src = rec["src"].tolist()
    rank = [RANK[s] for s in src]
    needed = set(RESOLVED + HF_ONLY + ["name", "sym", "ipo_id", "px_exchange", "url"])
    col = {f: rec[f].tolist() for f in needed if f in rec.columns}
    groups: dict[int, list[int]] = {}
    for i, e in enumerate(ent):
        groups.setdefault(int(e), []).append(i)
    fstats: dict[str, dict[str, int]] = {}
    rows = []
    for members in groups.values():
        members = sorted(members, key=lambda i: rank[i])
        hf = [i for i in members if src[i] == "hf"]
        row: dict[str, object] = {}
        for f in RESOLVED:
            if f in col and f not in ("market", *PRICE_FIELDS):
                if f == "issue_price":
                    val, disputed, used = _resolve_checked(f, [(src[i], col[f][i]) for i in members], fstats)
                    row[f] = val
                    row["_issue_price_disputed"] = disputed
                    row["_issue_candidates"] = [{"source": s, "value": float(v)} for s, v in used]
                elif f == "exchange":
                    val, disputed, used = _resolve_checked(f, [(src[i], col[f][i]) for i in members], fstats)
                    row[f] = val
                    row["_exchange_disputed"] = disputed
                    row["_exchange_candidates"] = [{"source": s, "value": str(v)} for s, v in used]
                else:
                    row[f] = _resolve_value(f, [(src[i], col[f][i]) for i in members], fstats)
        row["market"] = _resolve_value("market", [(src[i], col["market"][i]) for i in members], fstats)

        issue_exch = row.get("exchange")
        exch_disputed = bool(row.get("_exchange_disputed", False))
        px_ex_list = col.get("px_exchange", [""] * len(src))
        for pf in PRICE_FIELDS:
            if pf not in col:
                row[pf] = None
                continue
            triples = [(src[i], px_ex_list[i], col[pf][i]) for i in members]
            val, sel_ex, p_disp, p_rsn, cands, n_used = _resolve_price_field(
                pf, triples, issue_exch, exch_disputed, fstats, stats,
            )
            row[pf] = val
            if pf == "px_open":
                row["_selected_exchange"] = sel_ex
                row["_px_open_disputed"] = p_disp
                row["_px_open_conflict_reason"] = p_rsn
                row["_px_open_candidates"] = cands
                row["_n_open_sources"] = n_used
                row["_has_hf_primary_nse_open"] = any(
                    src[i] == "hf"
                    and not _isnull(col[pf][i])
                    and float(col[pf][i]) > 0
                    and "NSE" in LA.normalize_exchange_tokens(px_ex_list[i])
                    for i in members
                )
        for f in HF_ONLY:
            row[f] = col[f][hf[0]] if hf and f in col else None
        row["name"] = col["name"][members[0]]
        row["sym"] = next((col["sym"][i] for i in members if col["sym"][i]), "")
        row["ipo_id"] = col["ipo_id"][hf[0]] if hf else None
        row["source"] = "+".join(sorted({src[i] for i in members}))
        row["source_url"] = col["url"][hf[0]] if hf else col["url"][members[0]]
        rows.append(row)
    stats.update({f"field_{k}_{s}": v for k, d in fstats.items() for s, v in d.items()})
    return pd.DataFrame(rows)


def _universe(frame: pd.DataFrame, as_of: date, stats: dict[str, int]) -> pd.DataFrame:
    """Keep IPOs with a known market and a listing date in [START, as_of]. A Kaggle-only IPO must also carry an
    outcome (any subscription, listing price, or disputed price candidate), otherwise it is excluded.
    HF rows always stay. Everything else is counted."""
    has_disp = frame.get("_px_open_disputed", pd.Series(False, index=frame.index)).fillna(False)
    has_outcome = frame[SUB_FIELDS + ["px_open", "px_close"]].notna().any(axis=1) | has_disp
    from_hf = frame["ipo_id"].notna()
    no_market = frame["market"].isna()
    no_list = frame["listing"].isna()
    outside = ~no_list & ((frame["listing"] < START) | (frame["listing"] > pd.Timestamp(as_of)))
    no_outcome = ~from_hf & ~has_outcome
    stats["excluded_unknown_market"] = int((no_market & ~no_list).sum())
    stats["excluded_no_listing_date"] = int(no_list.sum())
    stats["excluded_outside_window"] = int((outside & ~no_market).sum())
    stats["excluded_kaggle_only_without_outcome"] = int((no_outcome & ~no_market & ~no_list & ~outside).sum())
    keep = ~no_market & ~no_list & ~outside & (from_hf | has_outcome)
    return frame[keep].reset_index(drop=True)


def _assign_unique_ids(frame: pd.DataFrame) -> list[str]:
    ids = [i if isinstance(i, str) else f"{m}:{d:%Y%m%d}:{n[:30] or 'x'}"
           for i, m, d, n in zip(frame["ipo_id"], frame["market"], frame["listing"], frame["name"])]
    seen: dict[str, int] = {}
    unique = []
    for i in ids:
        seen[i] = seen.get(i, 0) + 1
        unique.append(i if seen[i] == 1 else f"{i}#{seen[i]}")
    return unique


def _targets(frame: pd.DataFrame, stats: dict[str, int]) -> None:
    """Listing-day gains reconstructed via 100 * (listing_px / issue_price - 1), plus audit/quarantine tags."""
    issue = pd.to_numeric(frame["issue_price"], errors="coerce")
    px = {k: pd.to_numeric(frame[k], errors="coerce").where(lambda s: s > 0) for k in PRICE_FIELDS}
    bad_bar = ((px["px_open"] > px["px_high"]) | (px["px_open"] < px["px_low"])
               | (px["px_close"] > px["px_high"]) | (px["px_close"] < px["px_low"]))
    stats["bar_inconsistent_high_low_blanked"] = int(bad_bar.sum())

    for k, name in (("px_open", "open"), ("px_high", "high"), ("px_low", "low"), ("px_close", "close")):
        gains = []
        imp = 0
        for p_val, iss_val in zip(px[k].tolist(), issue.tolist()):
            g, cat = LA.reconstruct_opening_return(p_val, iss_val)
            if cat == "invalid_return":
                imp += 1
            gains.append(np.nan if g is None else g)
        s_gain = pd.Series(gains, index=frame.index, dtype="float64")
        stats[f"impossible_gain_{name}_blanked"] = imp
        if name in ("high", "low"):
            s_gain = s_gain.mask(bad_bar)
        stats[f"gain_{name}_outside_-90_500"] = int(((s_gain < -90) | (s_gain > 500)).sum())
        frame[f"list_{name}_gain_pct"] = s_gain

    # Classify each opening return into clean vs placeholder vs missing vs invalid denominator vs disputed.
    statuses: list[str] = []
    reasons: list[str] = []
    clean_open: list[float] = []
    cand_open: list[float] = []
    cand_details: list[str] = []
    is_disputed_flags: list[bool] = []

    for idx, row in frame.iterrows():
        iss_disp = bool(row.get("_issue_price_disputed", False))
        open_disp = bool(row.get("_px_open_disputed", False))
        open_rsn = str(row.get("_px_open_conflict_reason") or "")
        iss_px = LA._finite_float(row.get("issue_price"))
        open_px = LA._finite_float(px["px_open"].iloc[idx])
        high_px = LA._finite_float(px["px_high"].iloc[idx])
        low_px = LA._finite_float(px["px_low"].iloc[idx])
        close_px = LA._finite_float(px["px_close"].iloc[idx])
        n_open_srcs = int(row.get("_n_open_sources") or 0)
        has_hf_nse = bool(row.get("_has_hf_primary_nse_open", False))
        raw_open_gain = row.get("list_open_gain_pct")
        cands = list(row.get("_px_open_candidates") or [])
        iss_cands = list(row.get("_issue_candidates") or [])

        cand_gain = np.nan
        if cands and iss_px is not None and iss_px > 0:
            cand_gain, _ = LA.reconstruct_opening_return(cands[0]["value"], iss_px)
            cand_gain = np.nan if cand_gain is None else cand_gain
        elif iss_cands and open_px is not None and open_px > 0:
            cand_gain, _ = LA.reconstruct_opening_return(open_px, iss_cands[0]["value"])
            cand_gain = np.nan if cand_gain is None else cand_gain

        if iss_disp:
            st, rsn, pri, disp_flag = LA.STATUS_DISPUTED, "issue_price_conflict", np.nan, True
            cand_json = json.dumps({"issue_price_candidates": iss_cands, "px_open": open_px})
        elif open_disp:
            st = LA.STATUS_DISPUTED
            rsn = open_rsn or "price_conflict"
            pri, disp_flag = np.nan, True
            cand_json = json.dumps({"px_open_candidates": cands, "issue_price": iss_px})
        elif iss_px is None or iss_px <= 0.0:
            st, rsn, pri, disp_flag = LA.STATUS_INVALID_DENOMINATOR, "missing_or_nonpositive_issue_price", np.nan, False
            cand_json = "{}"
        elif open_px is None or open_px <= 0.0:
            st, rsn, pri, disp_flag = LA.STATUS_MISSING_PRICE, "missing_or_nonpositive_px_open", np.nan, False
            cand_json = "{}"
        elif pd.isna(raw_open_gain):
            # Reconstruct failed (< -100%).
            st, rsn, pri, disp_flag = LA.STATUS_DISPUTED, "gain_below_minus_100", np.nan, True
            cand_json = json.dumps({"px_open": open_px, "issue_price": iss_px})
        elif float(raw_open_gain) == 0.0:
            has_bar_move = (
                (high_px is not None and high_px > open_px)
                or (low_px is not None and low_px < open_px)
                or (close_px is not None and abs(close_px - open_px) > 1e-9)
            )
            all_flat_bar = (
                high_px is not None
                and low_px is not None
                and close_px is not None
                and high_px == open_px
                and low_px == open_px
                and close_px == open_px
            )
            if (n_open_srcs >= 2 and not all_flat_bar) or (has_hf_nse and has_bar_move):
                st = LA.STATUS_VERIFIED_FLAT
                rsn = "verified_flat_multi_source" if n_open_srcs >= 2 else "verified_flat_nse_ohlc"
                pri, disp_flag = 0.0, False
                cand_json = json.dumps({"px_open_candidates": cands})
            else:
                st = LA.STATUS_PLACEHOLDER_ZERO
                rsn = "degenerate_all_flat_bar" if all_flat_bar else "uncorroborated_zero_open_return"
                pri, disp_flag, cand_gain = np.nan, False, 0.0
                cand_json = json.dumps({"px_open_candidates": cands, "px_open": open_px, "issue_price": iss_px})
        else:
            st, rsn, pri, disp_flag = LA.STATUS_VALID_NONZERO, "reconstructed", float(raw_open_gain), False
            cand_json = "{}"

        statuses.append(st)
        reasons.append(rsn)
        clean_open.append(pri)
        cand_open.append(cand_gain)
        cand_details.append(cand_json)
        is_disputed_flags.append(disp_flag)

    frame["list_open_gain_pct"] = pd.Series(clean_open, index=frame.index, dtype="float64")
    frame["_open_label_status"] = statuses
    frame["_open_label_reason"] = reasons
    frame["_candidate_open_gain_pct"] = cand_open
    frame["_candidate_values"] = cand_details
    frame["_is_disputed"] = is_disputed_flags

    for key, st_name in (
        ("label_valid_nonzero", LA.STATUS_VALID_NONZERO),
        ("label_verified_flat", LA.STATUS_VERIFIED_FLAT),
        ("label_placeholder_zero", LA.STATUS_PLACEHOLDER_ZERO),
        ("label_missing_price", LA.STATUS_MISSING_PRICE),
        ("label_invalid_denominator", LA.STATUS_INVALID_DENOMINATOR),
        ("label_disputed", LA.STATUS_DISPUTED),
    ):
        stats[key] = sum(1 for x in statuses if x == st_name)


def _finalize(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index, columns=ALL_COLS, dtype="object")
    out["ipo_id"] = frame["_final_ipo_id"] if "_final_ipo_id" in frame.columns else _assign_unique_ids(frame)
    out["market"] = frame["market"]
    out["country"] = "IN"
    out["exchange"] = frame["exchange"]
    out["company"] = frame["company"].where(frame["company"].notna(), frame["name"])
    out["symbol"] = frame["sym"]
    out["sector"] = frame["sector"]
    out["open_date"] = frame["open_dt"]
    out["close_date"] = frame["close_dt"]
    out["listing_date"] = frame["listing"]
    out["currency"] = "INR"
    out["price_low"] = frame["price_low"]
    out["price_high"] = frame["price_high"]
    out["issue_price"] = frame["issue_price"]
    out["lot_size"] = frame["lot"]
    out["issue_size_m"] = frame["issue_cr"] * 10.0
    out["fresh_issue_pct"] = frame["fresh_pct"]
    out["ofs_pct"] = frame["ofs_pct"]
    out["pat_margin_pct"] = frame["pat_margin_pct"]
    out["is_loss_making"] = frame["is_loss_making"]
    for c in SUB_FIELDS + SUB_DAY_COLS:
        out[c] = frame[c]
    for c in ("list_open_gain_pct", "list_high_gain_pct", "list_low_gain_pct", "list_close_gain_pct"):
        out[c] = frame[c]
    for c in CONTEXT_COLS:
        out[c] = np.nan
    out["source"] = frame["source"]
    out["source_url"] = frame["source_url"]
    out["n_missing_core"] = out[["issue_price", "sub_total", "sub_retail", "list_open_gain_pct"]].isna().sum(axis=1)
    for c in ID_COLS + ["currency", "source", "source_url"]:
        out[c] = out[c].astype("string")
    for c in DATE_COLS:
        out[c] = pd.to_datetime(out[c]).astype("datetime64[ns]")
    for c in ALL_COLS:
        if c not in ID_COLS + DATE_COLS + ["currency", "source", "source_url"] and c != "n_missing_core":
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    out["n_missing_core"] = out["n_missing_core"].astype("int64")
    return out[ALL_COLS].reset_index(drop=True)


def _extract_audit_and_quarantine(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ld = pd.to_datetime(frame["listing"], errors="coerce")
    audit = pd.DataFrame({
        "ipo_id": pd.Series(frame["_final_ipo_id"], dtype="string"),
        "market": pd.Series(frame["market"], dtype="string"),
        "listing_date": ld,
        "listing_year": ld.dt.year.astype("Int64"),
        "exchange": pd.Series(frame["exchange"], dtype="string"),
        "selected_exchange": pd.Series(frame.get("_selected_exchange", ""), dtype="string"),
        "source": pd.Series(frame["source"], dtype="string"),
        "issue_price": pd.to_numeric(frame["issue_price"], errors="coerce"),
        "px_open": pd.to_numeric(frame["px_open"], errors="coerce"),
        "reconstructed_open_gain_pct": pd.to_numeric(frame["list_open_gain_pct"], errors="coerce"),
        "open_label_status": pd.Series(frame["_open_label_status"], dtype="string"),
        "open_label_reason": pd.Series(frame["_open_label_reason"], dtype="string"),
        "is_disputed": pd.Series(frame["_is_disputed"], dtype="bool"),
        "n_open_sources": pd.to_numeric(frame.get("_n_open_sources", 0), errors="coerce").fillna(0).astype("int64"),
    }, columns=LA.OPEN_AUDIT_COLS)

    q_mask = audit["open_label_status"].isin([LA.STATUS_DISPUTED, LA.STATUS_PLACEHOLDER_ZERO, LA.STATUS_UNRESOLVED])
    if not q_mask.any():
        return audit, LA.empty_quarantine_frame()

    q_sub = frame.loc[q_mask]
    quarantine = pd.DataFrame({
        "ipo_id": audit.loc[q_mask, "ipo_id"].to_numpy(),
        "market": audit.loc[q_mask, "market"].to_numpy(),
        "listing_date": audit.loc[q_mask, "listing_date"].to_numpy(),
        "exchange": audit.loc[q_mask, "exchange"].to_numpy(),
        "selected_exchange": audit.loc[q_mask, "selected_exchange"].to_numpy(),
        "open_label_status": audit.loc[q_mask, "open_label_status"].to_numpy(),
        "open_label_reason": audit.loc[q_mask, "open_label_reason"].to_numpy(),
        "issue_price": audit.loc[q_mask, "issue_price"].to_numpy(),
        "px_open": audit.loc[q_mask, "px_open"].to_numpy(),
        "reconstructed_open_gain_pct": audit.loc[q_mask, "reconstructed_open_gain_pct"].to_numpy(),
        "candidate_open_gain_pct": pd.to_numeric(q_sub["_candidate_open_gain_pct"], errors="coerce").to_numpy(),
        "candidate_values": pd.Series(q_sub["_candidate_values"], dtype="string").to_numpy(),
        "source": audit.loc[q_mask, "source"].to_numpy(),
    }, columns=LA.QUARANTINE_COLS).reset_index(drop=True)
    return audit, quarantine


def build_india_with_audit(
    raw_dir: Path = RAW_DIR,
    kaggle_dir: Path | None = KAGGLE_DIR,
    as_of: date | None = None,
) -> IndiaBuildResult:
    """Build India table plus per-issue label verification audit and quarantined conflict rows."""
    stats: dict[str, int] = {}
    as_of = as_of or date.today()
    recs = [_hf_records(raw_dir, "IN_MAIN", stats), _hf_records(raw_dir, "IN_SME", stats)]
    if kaggle_dir is not None:
        kg = _drop_exact_duplicates(KS.load_all(kaggle_dir), stats)
        for c in EXTRA:
            kg[c] = np.nan
        recs.append(kg)
    rec = pd.concat(recs, ignore_index=True)
    ent_all = _link(rec)
    frame = _entity_frame(rec, ent_all, as_of, stats)
    frame = _universe(frame, as_of, stats)
    _targets(frame, stats)
    frame["_final_ipo_id"] = _assign_unique_ids(frame)
    audit, quarantine = _extract_audit_and_quarantine(frame)
    out = _finalize(frame)
    out.attrs["label_status"] = {
        str(r.ipo_id): [str(r.open_label_status), str(r.open_label_reason)]
        for r in audit.itertuples(index=False)
    }
    out.attrs["secondary_exchange_excluded"] = int(stats.get("secondary_exchange_price_excluded", 0))
    return IndiaBuildResult(frame=out, audit=audit, quarantine=quarantine, stats=stats)


def build_india(raw_dir: Path = RAW_DIR, kaggle_dir: Path | None = KAGGLE_DIR, as_of: date | None = None,
                stats: dict[str, int] | None = None) -> pd.DataFrame:
    """One row per India IPO (IN_MAIN, IN_SME), columns exactly schema.ALL_COLS.

    kaggle_dir=None builds from HF alone (used by tests). Missing or changed files raise SourceError.
    `stats` (optional) receives counts for the caller to print.
    """
    result = build_india_with_audit(raw_dir=raw_dir, kaggle_dir=kaggle_dir, as_of=as_of)
    if stats is not None:
        stats.update(result.stats)
    return result.frame


def coverage_table(df: pd.DataFrame) -> str:
    """Per market: row count and non-null % for every schema column."""
    rows = []
    for market, sub in df.groupby("market"):
        pct = (sub.notna().mean() * 100).round(0).astype(int)
        rows.append(pd.Series(pct, name=f"{market} (n={len(sub)})"))
    return pd.concat(rows, axis=1).T.to_string()


def category_coverage_by_year(df: pd.DataFrame) -> str:
    """Non-null % of the category subscription columns by listing year, per market."""
    parts = []
    for market, sub in df.groupby("market"):
        year = sub["listing_date"].dt.year
        t = sub.groupby(year)[SUB_FIELDS].agg(lambda s: s.notna().mean() * 100).round(0).astype(int)
        t["n"] = sub.groupby(year).size()
        parts.append(f"{market}\n{t.to_string()}")
    return "\n\n".join(parts)


def download(dest: Path = RAW_DIR) -> Path:
    """Fetch the HF workbooks into dest. Any failure becomes a SourceError."""
    try:
        from huggingface_hub import snapshot_download  # dev extra; imported here so tests never need it
        snapshot_download(repo_id=HF_REPO, repo_type="dataset", local_dir=str(dest),
                          allow_patterns=[MAIN_FILE, SME_FILE, "README.md"])
    except Exception as exc:  # network, DNS, HTTP status, timeout, or a missing package
        raise SourceError(f"download from huggingface.co/datasets/{HF_REPO} failed: {exc}") from exc
    return dest


def main() -> None:
    if not (RAW_DIR / MAIN_FILE).exists():
        print(f"downloading {HF_REPO} into {RAW_DIR}")
        download(RAW_DIR)
    res = build_india_with_audit()
    df, stats = res.frame, res.stats
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PARQUET, index=False)
    res.audit.to_parquet(OUT_PARQUET.with_name("india_label_audit.parquet"), index=False)
    res.quarantine.to_parquet(OUT_PARQUET.with_name("india_label_quarantine.parquet"), index=False)
    print(f"wrote {OUT_PARQUET} rows={len(df)}")
    print("counts by market:", df["market"].value_counts().to_dict())
    print("listing date range:", df["listing_date"].min().date(), "to", df["listing_date"].max().date())
    print("non-null % per column (market in rows):")
    print(coverage_table(df))
    print("category subscription coverage by listing year:")
    print(category_coverage_by_year(df))
    print("rows with list_open_gain_pct NaN:", int(df["list_open_gain_pct"].isna().sum()))
    print("stats:", stats)


if __name__ == "__main__":
    main()
