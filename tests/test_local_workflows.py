from datetime import date, datetime, timezone
import pandas as pd
import pytest
from ipo_radar.schema import LiveIPO
from ipo_radar.cli.workflows import historical_peers, disclose_readings

NOW = datetime(2026, 1, 5, tzinfo=timezone.utc)

def target():
    return LiveIPO('target', 'IN_MAIN', 'Target', open_date=date(2026, 1, 4), issue_size_m=100, sub_by_day={1: {'sub_total': 2}})

def history(n):
    return pd.DataFrame([dict(ipo_id=f'p{i}', market='IN_MAIN', issue_size_m=100, listing_date='2025-12-01', list_open_gain_pct=float(i-10), sub_total_d1=2) for i in range(n)])

@pytest.mark.parametrize('n,available', [(19, False), (20, True)])
def test_twenty_gate_and_ties(n, available):
    result = historical_peers(target(), history(n), NOW)
    assert result['count'] == n
    assert (result['distribution'] is not None) == available
    assert result['subscription_percentile'] == (100 if available else None)
    if available:
        assert result['negative_count'] == 10

def test_future_missing_segment_size_duplicate_excluded():
    h = history(20)
    h.loc[0, 'listing_date'] = '2026-01-04'
    h.loc[1, 'sub_total_d1'] = None
    h.loc[2, 'market'] = 'IN_SME'
    h.loc[3, 'issue_size_m'] = 201
    h.loc[4, 'list_open_gain_pct'] = float('inf')
    h = pd.concat([h, h.iloc[[5]]])
    result = historical_peers(target(), h, NOW)
    assert result['count'] == 14
    assert result['distribution'] is None

def test_missing_input_and_reading_disclosure():
    ipo = target(); ipo.issue_size_m = None
    assert historical_peers(ipo, history(20), NOW)['distribution'] is None
    rows = disclose_readings([{'observed_at_utc': '2026-01-04T23:00:00Z', 'value': None}, {'value': 0}], NOW)
    assert rows[0]['age_seconds'] == 3600
    assert rows[0]['missing'] is True
    assert rows[1]['missing'] is False
    assert rows[1]['age_seconds'] is None
    assert all(r['velocity'] is None for r in rows)
