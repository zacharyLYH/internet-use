import time


def elapsed_ms(started_at: float) -> int:
    """Whole milliseconds since a ``time.monotonic()`` reading."""
    return int((time.monotonic() - started_at) * 1000)
