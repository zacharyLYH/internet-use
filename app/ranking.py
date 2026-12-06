"""Deterministic MMR-lite ordering: best hit first, redundant hits after."""

import math
from collections.abc import Sequence
from datetime import datetime, timezone
from urllib.parse import urlsplit

from app.parser import SearchHit

SECONDS_PER_DAY = 86400.0


def rank_hits(
    hits: Sequence[SearchHit],
    *,
    now: datetime,
    cat_penalty: float = 0.15,
    host_penalty: float = 0.25,
    engine_alpha: float = 0.1,
    recency_halflife_days: float = 90.0,
    recency_beta: float = 0.2,
) -> list[SearchHit]:
    """Pick the highest-scoring hit not redundant with the ones already picked."""
    candidates = list(enumerate(hits))
    max_score = max((hit["score"] for hit in hits), default=0.0)
    base_scores = {
        index: _base(hit, max_score, engine_alpha, recency_halflife_days, recency_beta, now)
        for index, hit in candidates
    }
    category_counts: dict[str, int] = {}
    host_counts: dict[str, int] = {}
    ordered: list[SearchHit] = []

    def adjusted(candidate: tuple[int, SearchHit]) -> tuple[float, int]:
        index, hit = candidate
        penalty = category_counts.get(hit["category"], 0) * cat_penalty + host_counts.get(
            _host(hit), 0
        ) * host_penalty
        return base_scores[index] - penalty, -index

    while candidates:
        index, hit = max(candidates, key=adjusted)
        candidates.remove((index, hit))
        ordered.append(hit)
        category_counts[hit["category"]] = category_counts.get(hit["category"], 0) + 1
        host_counts[_host(hit)] = host_counts.get(_host(hit), 0) + 1
    return ordered


def _base(
    hit: SearchHit,
    max_score: float,
    engine_alpha: float,
    halflife_days: float,
    recency_beta: float,
    now: datetime,
) -> float:
    normalized = hit["score"] / max_score if max_score > 0 else 0.0
    agreement = 1.0 + engine_alpha * max(0, len(hit["engines"]) - 1)
    return normalized * agreement + recency_beta * _recency(hit["published"], halflife_days, now)


def _recency(published: str | None, halflife_days: float, now: datetime) -> float:
    if not published or halflife_days <= 0:
        return 0.0
    try:
        published_at = datetime.fromisoformat(published.replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    if published_at.tzinfo is None:
        published_at = published_at.replace(tzinfo=timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    age_days = max(0.0, (now - published_at).total_seconds() / SECONDS_PER_DAY)
    return math.exp(-age_days / halflife_days)


def _host(hit: SearchHit) -> str:
    return (urlsplit(hit["url"]).hostname or "").lower()
