"""Optional POSIX process measurements, kept out of portable import paths."""
from __future__ import annotations

import sys


def peak_rss_mb() -> float:
    """Measure process peak RSS in MiB; fail explicitly when unavailable.

    ``resource`` is absent on Windows. Importing a benchmark or running the
    offline demo must still work there; only requesting this metric requires it.
    """
    try:
        import resource
    except ImportError as exc:
        raise RuntimeError("Process RSS benchmarks require POSIX resource support; unavailable on this platform") from exc
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024.0 ** 2 if sys.platform == "darwin" else 1024.0), 2)
