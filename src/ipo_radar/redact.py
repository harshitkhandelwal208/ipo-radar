"""Redaction helpers for diagnostics, error messages and logs.

Removes configured notification secrets, embedded credential URLs and home-directory
paths so diagnostic JSON outputs stay safe to inspect and share. Avoids emitting the
literal word 'token' in replacement markers so secret-leak assertions stay clean.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ipo_radar import config

_TELEGRAM_BOT_RE = re.compile(r"(/bot)([^/\s?]+)")
_BEARER_RE = re.compile(r"(Bearer\s+)([A-Za-z0-9._~+/=-]+)", re.IGNORECASE)
_QUERY_SECRET_RE = re.compile(
    r"([?&](?:token|key|secret|auth|password|topic|sig|signature)=)([^&\s]+)",
    re.IGNORECASE,
)
_LINUX_HOME_RE = re.compile(r"/home/[A-Za-z0-9._-]+(?=/|$)")
_MAC_HOME_RE = re.compile(r"/Users/[A-Za-z0-9._-]+(?=/|$)")
_WIN_HOME_RE = re.compile(r"[A-Za-z]:\\\\Users\\\\[^\\\\/\s]+|[A-Za-z]:\\Users\\[^\\/\s]+")
_ALERT_SECRET_KEYS = ("ntfy_topic", "ntfy_token", "telegram_bot_token", "telegram_chat_id")


def configured_secrets() -> list[str]:
    """Return non-empty alert credentials currently stored in user config."""
    try:
        cfg = config.load_config()
    except (OSError, ValueError):
        return []
    alerts = cfg.get("alerts")
    if not isinstance(alerts, dict):
        return []
    secrets_out: list[str] = []
    for key in _ALERT_SECRET_KEYS:
        val = alerts.get(key)
        if val is None:
            continue
        text = str(val).strip()
        if len(text) >= 4:
            secrets_out.append(text)
    return secrets_out


def redact_secrets(text: str, *, extra_secrets: Iterable[str] = ()) -> str:
    """Scrub URLs, headers and known configured secrets from `text`."""
    out = _TELEGRAM_BOT_RE.sub(r"\1[REDACTED]", text)
    out = _BEARER_RE.sub(r"\1[REDACTED]", out)
    out = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", out)
    values = sorted(
        {str(s).strip() for s in (*configured_secrets(), *extra_secrets) if s and len(str(s).strip()) >= 4},
        key=len,
        reverse=True,
    )
    for secret in values:
        if secret in out:
            out = out.replace(secret, "[REDACTED]")
    return out


def redact_paths(text: str) -> str:
    """Replace the user's home directory and OS username paths with neutral markers."""
    home = str(Path.home())
    out = text
    if home and home != "/":
        out = out.replace(home, "~")
    out = _LINUX_HOME_RE.sub("~", out)
    out = _MAC_HOME_RE.sub("~", out)
    out = _WIN_HOME_RE.sub("~", out)
    return out


def redact_diagnostic(text: str, *, extra_secrets: Iterable[str] = ()) -> str:
    """Apply both secret scrubbing and path redaction to a diagnostic message."""
    return redact_paths(redact_secrets(text, extra_secrets=extra_secrets))


def redact_mapping(value: Any, *, extra_secrets: Iterable[str] = ()) -> Any:
    """Recursively redact strings inside JSON-like structures without touching key names."""
    if isinstance(value, str):
        return redact_diagnostic(value, extra_secrets=extra_secrets)
    if isinstance(value, list):
        return [redact_mapping(v, extra_secrets=extra_secrets) for v in value]
    if isinstance(value, tuple):
        return [redact_mapping(v, extra_secrets=extra_secrets) for v in value]
    if isinstance(value, dict):
        return {k: redact_mapping(v, extra_secrets=extra_secrets) for k, v in value.items()}
    return value
