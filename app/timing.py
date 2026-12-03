"""Timing helper shared by the stages that log durations."""

import time


def elapsed_ms(started: float) -> int:
    """Whole milliseconds since a ``time.monotonic()`` reading."""
    return int((time.monotonic() - started) * 1000)
