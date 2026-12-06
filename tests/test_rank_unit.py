from datetime import datetime, timezone

from app.parser import SearchHit
from app.ranking import rank_hits

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def hit(
    url: str,
    *,
    title: str = "T",
    score: float = 1.0,
    engines: tuple[str, ...] = ("one",),
    category: str = "general",
    published: str | None = None,
) -> SearchHit:
    return SearchHit(
        title=title,
        url=url,
        snippet="",
        engines=list(engines),
        category=category,
        score=score,
        published=published,
    )


def titles(hits: list[SearchHit]) -> list[str]:
    return [search_hit["title"] for search_hit in hits]


def test_distinct_categories_keep_score_order() -> None:
    hits = [
        hit("https://a.test/1", title="a", score=0.25, category="one"),
        hit("https://b.test/2", title="b", score=1.0, category="two"),
        hit("https://c.test/3", title="c", score=0.5, category="three"),
    ]

    assert titles(rank_hits(hits, now=NOW)) == ["b", "c", "a"]


def test_category_penalty_lifts_another_category_to_second() -> None:
    hits = [
        hit("https://a.test/1", title="a", score=1.0, category="news"),
        hit("https://b.test/2", title="b", score=0.7, category="news"),
        hit("https://c.test/3", title="c", score=0.68, category="news"),
        hit("https://d.test/4", title="d", score=0.6, category="blog"),
    ]

    assert titles(rank_hits(hits, now=NOW)) == ["a", "d", "b", "c"]


def test_host_penalty_demotes_the_second_hit_from_a_host() -> None:
    hits = [
        hit("https://x.test/a", title="a", category="one"),
        hit("https://x.test/b", title="b", category="two"),
        hit("https://y.test/c", title="c", category="three"),
    ]

    assert titles(rank_hits(hits, now=NOW)) == ["a", "c", "b"]


def test_engine_agreement_outranks_a_single_engine_hit() -> None:
    hits = [
        hit("https://a.test/1", title="single", engines=("one",)),
        hit("https://b.test/2", title="agreed", engines=("one", "two")),
    ]

    assert titles(rank_hits(hits, now=NOW)) == ["agreed", "single"]


def test_recent_hit_outranks_an_equally_scored_old_hit() -> None:
    hits = [
        hit("https://a.test/1", title="old", published="2020-01-01T00:00:00"),
        hit("https://b.test/2", title="recent", published="2025-12-31T00:00:00"),
    ]

    assert titles(rank_hits(hits, now=NOW)) == ["recent", "old"]


def test_hit_without_a_date_gets_no_recency_boost() -> None:
    hits = [
        hit("https://a.test/1", title="undated", published=None),
        hit("https://b.test/2", title="recent", published="2025-12-31T00:00:00"),
    ]

    assert titles(rank_hits(hits, now=NOW)) == ["recent", "undated"]


def test_empty_and_single_hit_are_unchanged() -> None:
    single = [hit("https://a.test/1", title="only")]

    assert rank_hits([], now=NOW) == []
    assert titles(rank_hits(single, now=NOW)) == ["only"]


def test_malformed_date_is_treated_as_undated() -> None:
    hits = [
        hit("https://a.test/1", title="bad", published="not-a-date"),
        hit("https://b.test/2", title="recent", published="2025-12-31T00:00:00"),
    ]

    assert titles(rank_hits(hits, now=NOW)) == ["recent", "bad"]


def test_zero_halflife_disables_the_recency_boost() -> None:
    hits = [
        hit("https://a.test/1", title="old", published="2020-01-01T00:00:00"),
        hit("https://b.test/2", title="recent", published="2025-12-31T00:00:00"),
    ]

    assert titles(rank_hits(hits, now=NOW, recency_halflife_days=0.0)) == [
        "old",
        "recent",
    ]


def test_all_zero_scores_are_deterministic() -> None:
    hits = [
        hit("https://a.test/1", title="a", score=0.0, category="one"),
        hit("https://b.test/2", title="b", score=0.0, category="two"),
    ]

    assert titles(rank_hits(hits, now=NOW)) == ["a", "b"]


def test_host_penalty_is_configurable() -> None:
    hits = [
        hit("https://x.test/a", title="a", category="one"),
        hit("https://x.test/b", title="b", category="two"),
        hit("https://y.test/c", title="c", category="three"),
    ]

    assert titles(rank_hits(hits, now=NOW)) == ["a", "c", "b"]
    assert titles(rank_hits(hits, now=NOW, host_penalty=0.0)) == ["a", "b", "c"]


def test_input_order_does_not_change_a_distinct_score_ordering() -> None:
    hits = [
        hit("https://a.test/1", title="a", score=0.2, category="one"),
        hit("https://b.test/2", title="b", score=0.9, category="two"),
        hit("https://c.test/3", title="c", score=0.5, category="three"),
        hit("https://d.test/4", title="d", score=0.7, category="four"),
    ]

    forward = titles(rank_hits(hits, now=NOW))
    backward = titles(rank_hits(list(reversed(hits)), now=NOW))

    assert forward == ["b", "d", "c", "a"]
    assert backward == forward
