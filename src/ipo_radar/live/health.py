"""One cheap request per source, so `ipo doctor` can say which feed is down without a full fetch.

The cheapest real endpoints are used: NSE's current-issue JSON (after the cookie warm-up), Chittorgarh's
robots.txt, and ntfy.sh's health route.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime

from ipo_radar import config
from ipo_radar.live import _http, chittorgarh, nse
from ipo_radar.redact import redact_diagnostic

NTFY_HEALTH = "https://ntfy.sh/v1/health"


@dataclass
class SourceHealth:
    name: str
    ok: bool
    latency_ms: float | None
    detail: str
    last_success: datetime | None
    row_count: int | None = None
    parser_failures: int = 0


def _probe(name: str, check) -> SourceHealth:
    start = time.monotonic()
    try:
        result = check()
    except Exception as exc:  # a diagnostic must report a broken check, not die on it
        return SourceHealth(name, False, None, redact_diagnostic(f"{type(exc).__name__}: {exc}"), None)
    latency = round((time.monotonic() - start) * 1000, 1)
    if isinstance(result, tuple):
        detail, row_count = result
    else:
        detail, row_count = str(result), None
    return SourceHealth(name, True, latency, redact_diagnostic(detail), datetime.now().astimezone(), row_count=row_count)


def _check_nse() -> tuple[str, int | None]:
    with _http.make_client() as client:
        _http.get(client, nse.REFERER, nse.SOURCE, headers={"Accept": "text/html"}, retries=0)
        body = _http.get(client, nse.BASE + nse.CURRENT, nse.SOURCE, headers=nse._api_headers(), retries=0)
    row_count: int | None = None
    try:
        payload = json.loads(body)
        if isinstance(payload, list):
            row_count = len(payload)
    except ValueError:
        pass
    return f"ipo-current-issue returned {len(body)} bytes", row_count


def _check_chittorgarh() -> str:
    with _http.make_client() as client:
        body = _http.get(client, chittorgarh.BASE + "/robots.txt", chittorgarh.SOURCE, retries=0)
    return f"robots.txt returned {len(body)} bytes"


def _check_ntfy() -> str:
    with _http.make_client(user_agent=config.USER_AGENT) as client:  # the project's own UA: an API, not a page
        body = _http.get(client, NTFY_HEALTH, "ntfy", retries=0)
    return f"ntfy.sh health: {body.decode(errors='replace').strip()[:80]}"


def check_sources() -> list[SourceHealth]:
    """Probe every source once and report. Never raises: a failing source is a row with ok=False."""
    return [
        _probe("nse", _check_nse),
        _probe("chittorgarh", _check_chittorgarh),
        _probe("ntfy", _check_ntfy),
    ]
