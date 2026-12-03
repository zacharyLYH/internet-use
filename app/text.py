"""Small string normalisations shared by the extraction stages.

The stages all deal with untrusted, loosely typed payloads (search JSON,
platform JSON, yt-dlp metadata), so they need the same three operations:
treat anything that is not a string as empty, collapse whitespace, and clip to
a budget. Keeping them here avoids six slightly different private copies.
"""

from collections.abc import Iterable

ELLIPSIS = "…"
FACT_SEPARATOR = " · "


def strip_text(value: object) -> str:
    """The value when it is a string, trimmed; otherwise an empty string."""
    return value.strip() if isinstance(value, str) else ""


def one_line(value: object) -> str:
    """Trimmed single line with runs of whitespace collapsed; "" for non-strings."""
    return " ".join(strip_text(value).split())


def clip_line(text: str, limit: int, *, suffix: str = ELLIPSIS) -> str:
    """Trim text to at most ``limit`` characters, marking the cut."""
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + suffix


def join_facts(facts: Iterable[str]) -> str:
    """Join the non-empty facts, e.g. ``r/Python · u/alice · 42 points``."""
    return FACT_SEPARATOR.join(fact for fact in facts if fact)
