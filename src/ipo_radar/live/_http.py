"""Polite HTTP for the live sources: one request per second per host, raw copies on disk, and every
failure (timeout, non-200, empty body) raised as SourceError so callers never see a half answer.

Sites block the default python-httpx User-Agent, so each source passes a browser-like UA. The project
UA (config.USER_AGENT) is still used by health checks against the ntfy.sh API.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
import math
from pathlib import Path
import threading
import time

import httpx

from ipo_radar import config
from ipo_radar.errors import SourceError
from ipo_radar.redact import redact_secrets

BROWSER_UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
MIN_INTERVAL_S = 1.0  # per host; tests set this to 0
TIMEOUT_S = 20.0
MAX_TIMEOUT_S = 30.0
MAX_RETRIES = 2
RETRY_BACKOFF_S = 0.25
MAX_RETRY_AFTER_S = 10.0
RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})

_sleep: Callable[[float], None] = time.sleep


class HTTPStatusError(SourceError):
    """A non-200 answer. Carries the status so callers can decide to retry (403 may clear after a cookie)."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


_lock = threading.Lock()
_last_request: dict[str, float] = {}


def parse_retry_after(header: str | None, *, now: datetime | None = None) -> float | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date), bounded to [0, MAX_RETRY_AFTER_S]."""
    if not header:
        return None
    text = header.strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        seconds = math.nan
    else:
        if math.isfinite(seconds):
            return max(0.0, min(seconds, MAX_RETRY_AFTER_S))
        return None
    try:
        dt = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    ref = now or datetime.now(UTC)
    return max(0.0, min((dt - ref).total_seconds(), MAX_RETRY_AFTER_S))


def _backoff(attempt: int) -> float:
    return max(0.0, min(RETRY_BACKOFF_S * (2**attempt), MAX_RETRY_AFTER_S))


def make_client(
    transport: httpx.BaseTransport | None = None,
    user_agent: str = BROWSER_UA,
    timeout: float = TIMEOUT_S,
) -> httpx.Client:
    """A client with a cookie jar (NSE needs the home-page cookie) and redirects followed."""
    bounded_timeout = max(0.1, min(float(timeout), MAX_TIMEOUT_S))
    return httpx.Client(
        headers={"User-Agent": user_agent, "Accept-Language": "en-US,en;q=0.9"},
        timeout=bounded_timeout,
        follow_redirects=True,
        transport=transport,
    )


def _throttle(host: str) -> None:
    with _lock:
        now = time.monotonic()
        wait = _last_request.get(host, 0.0) + MIN_INTERVAL_S - now
        _last_request[host] = now + max(wait, 0.0)
    if wait > 0:
        _sleep(wait)


def get(
    client: httpx.Client,
    url: str,
    source: str,
    *,
    headers: dict[str, str] | None = None,
    retries: int | None = None,
    sleep: Callable[[float], None] | None = None,
) -> bytes:
    """GET with throttling and bounded retries on 429/5xx/network timeouts. Raises SourceError on failure."""
    max_attempts = 1 + (MAX_RETRIES if retries is None else max(0, int(retries)))
    wait_fn = _sleep if sleep is None else sleep
    host = httpx.URL(url).host
    safe_url = redact_secrets(url)

    for attempt in range(max_attempts):
        _throttle(host)
        try:
            resp = client.get(url, headers=headers)
        except httpx.TimeoutException as exc:
            if attempt < max_attempts - 1:
                delay = _backoff(attempt)
                if delay > 0:
                    wait_fn(delay)
                continue
            raise SourceError(f"{source}: timeout fetching {safe_url}") from exc
        except httpx.HTTPError as exc:
            if attempt < max_attempts - 1:
                delay = _backoff(attempt)
                if delay > 0:
                    wait_fn(delay)
                continue
            raise SourceError(f"{source}: network error fetching {safe_url}: {redact_secrets(str(exc))}") from exc

        if resp.status_code != 200:
            if resp.status_code in RETRYABLE_STATUSES and attempt < max_attempts - 1:
                delay = parse_retry_after(resp.headers.get("Retry-After")) if resp.status_code == 429 else None
                if delay is None:
                    delay = _backoff(attempt)
                if delay > 0:
                    wait_fn(delay)
                continue
            hint = " (rate limited)" if resp.status_code == 429 else " (blocked?)" if resp.status_code == 403 else ""
            raise HTTPStatusError(f"{source}: HTTP {resp.status_code} for {safe_url}{hint}", resp.status_code)

        if not resp.content.strip():
            raise SourceError(f"{source}: empty body for {safe_url}")
        return resp.content

    raise SourceError(f"{source}: exhausted retries fetching {safe_url}")


def save_raw(source: str, name: str, body: bytes) -> Path:
    """Keep the latest raw copy per name under data/raw/<source>/ (overwritten, so the folder stays bounded)."""
    folder = config.RAW / source
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(body)
    return path
