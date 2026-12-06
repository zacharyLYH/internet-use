from app.urls import extract_urls


def test_extracts_url_and_strips_it_from_query() -> None:
    assert extract_urls("summarize https://example.com/a please") == (
        ["https://example.com/a"],
        "summarize please",
    )


def test_pulls_out_every_url_in_order() -> None:
    assert extract_urls("compare https://a.com/x and https://b.com/y now") == (
        ["https://a.com/x", "https://b.com/y"],
        "compare and now",
    )


def test_trims_trailing_punctuation_from_the_url() -> None:
    assert extract_urls("see https://example.com/a.") == (
        ["https://example.com/a"],
        "see",
    )


def test_returns_no_urls_when_there_is_none() -> None:
    assert extract_urls("just a plain query") == ([], "just a plain query")


def test_ignores_non_http_schemes() -> None:
    assert extract_urls("ftp://example.com/file") == ([], "ftp://example.com/file")


def test_dedupes_repeated_urls_by_canonical_key() -> None:
    assert extract_urls("https://a.com/x and https://a.com/x/") == (
        ["https://a.com/x"],
        "and",
    )


def test_collapses_whitespace_left_behind() -> None:
    assert extract_urls("  before   https://example.com/a   after  ") == (
        ["https://example.com/a"],
        "before after",
    )