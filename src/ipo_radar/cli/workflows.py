"""Read-only local workflows. Historical descriptions are never forecasts."""
from __future__ import annotations

from datetime import datetime
import math
import pandas as pd

from ipo_radar.schema import LiveIPO

MIN_MATCHES = 20


def number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def historical_peers(ipo: LiveIPO, history: pd.DataFrame | None, now: datetime) -> dict:
    # Use completed daily sessions only: an intraday reading cannot be compared
    # with an end-of-day historical value without look-ahead.
    stage = 'pre_open'
    if ipo.close_date and now.date() > ipo.close_date:
        stage = 'close'
    elif ipo.open_date and now.date() >= ipo.open_date:
        completed = [day for day in (1, 2) if day in ipo.sub_by_day and now.date() > ipo.open_date]
        stage = f'day{max(completed)}' if completed else 'intraday_unmatched'
    key = 'sub_total' + ({'day1': '_d1', 'day2': '_d2'}.get(stage, ''))
    current = number(ipo.sub_by_day.get(int(stage[-1]), {}).get('sub_total')) if stage in ('day1', 'day2') else None
    if stage == 'close':
        current = number(ipo.sub.get('sub_total').value) if ipo.sub.get('sub_total') else None
    result = dict(kind='historical_description', stage=stage, count=0, minimum_matches=MIN_MATCHES,
                  criteria='Same segment; issue size 0.5–2 times target; listing strictly before target open and today; completed session only. No automatic widening.',
                  size_min_m=None, size_max_m=None, distribution=None, negative_count=None,
                  negative_pct=None, subscription_percentile=None, reason=None)
    if stage == 'intraday_unmatched':
        result['reason'] = 'No completed target session reading; intraday values are not comparable with historical end-of-day totals.'
        return result
    size = number(ipo.issue_size_m)
    if not ipo.open_date or size is None or size <= 0 or not ipo.market:
        result['reason'] = 'Missing target opening date, segment or issue size; comparison unavailable.'
        return result
    result.update(size_min_m=size / 2, size_max_m=size * 2)
    required = {'market', 'issue_size_m', 'listing_date', 'list_open_gain_pct', 'ipo_id'}
    if history is None or not required.issubset(history.columns):
        result['reason'] = 'Historical data unavailable or missing required matching fields.'
        return result
    h = history.copy()
    dates = pd.to_datetime(h['listing_date'], errors='coerce', utc=True)
    sizes = pd.to_numeric(h['issue_size_m'], errors='coerce')
    gains = pd.to_numeric(h['list_open_gain_pct'], errors='coerce')
    mask = ((h['market'] == ipo.market) & sizes.between(size / 2, size * 2)
            & (dates < pd.Timestamp(min(ipo.open_date, now.date()), tz='UTC'))
            & (h['ipo_id'] != ipo.ipo_id) & gains.map(lambda v: number(v) is not None))
    if stage != 'pre_open':
        if key not in h:
            result['reason'] = f'No historical {stage} subscription readings; comparison unavailable.'
            return result
        mask &= pd.to_numeric(h[key], errors='coerce').map(lambda v: number(v) is not None and v >= 0)
    h = h[mask]
    h = h[~h['ipo_id'].duplicated(keep=False)]  # ambiguous duplicate identities are excluded
    result['count'] = len(h)
    if len(h) < MIN_MATCHES:
        result['reason'] = f'Insufficient coverage: {len(h)} matches; at least {MIN_MATCHES} required. Criteria were not widened.'
        return result
    vals = pd.to_numeric(h['list_open_gain_pct'])
    result['distribution'] = {f'p{q}': float(vals.quantile(q / 100)) for q in (10, 50, 90)}
    result['negative_count'] = int((vals < 0).sum())
    result['negative_pct'] = float((vals < 0).mean() * 100)
    if current is not None and stage != 'pre_open':
        result['subscription_percentile'] = round(float((pd.to_numeric(h[key]) <= current).mean() * 100))
    result['reason'] = 'Past listing-open returns, not a prediction. Ties count at or below the target. Missing session readings are excluded.'
    return result


def disclose_readings(events: list[dict], now: datetime) -> list[dict]:
    """Observation age belongs to each reading, never to the cache fetch."""
    out = []
    previous = {}
    for row in events:
        item = dict(row)
        stamp = pd.to_datetime(row.get('observed_at_utc'), errors='coerce', utc=True)
        item['age_seconds'] = max(0, (pd.Timestamp(now) - stamp).total_seconds()) if pd.notna(stamp) else None
        value = number(row.get('value'))
        item['missing'] = value is None
        identity = (row.get('category'), row.get('provider'), row.get('unit'))
        prior = previous.get(identity)
        item['change'] = value - prior if value is not None and prior is not None else None
        if value is not None:
            previous[identity] = value
        # Sparse, mixed-provider and irregular snapshots do not support a rate.
        item['velocity'] = None
        item['velocity_reason'] = 'Suppressed: comparable, regular bidding-session intervals have not been established.'
        out.append(item)
    return out
