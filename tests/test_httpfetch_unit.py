from collections.abc import Callable

import httpx
import pytest

import app.httpfetch as httpfetch
from app.httpfetch import HttpFailure, HttpSuccess, extract_http_text
from tests.test_utils import ARTICLE_HTML

Handler = Callable[[httpx.Request], httpx.Response]

X_URL = "https://x.com/someone/status/123"
ARTICLE_URL = "https://example.com/post"
REDDIT_URL = "https://www.reddit.com/r/Python/comments/yqrr94/python_async_guide/"
REDDIT_POST_ID = "yqrr94"
HN_URL = "https://news.ycombinator.com/item?id=8863"


@pytest.fixture(autouse=True)
def public_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep unit tests offline: every host counts as public here."""
    monkeypatch.setattr(httpfetch, "is_public_http_url", lambda url: True)


def _client(handler: Handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _html(content: str, status: int = 200) -> httpx.Response:
    return httpx.Response(
        status,
        headers={"content-type": "text/html; charset=utf-8"},
        content=content.encode("utf-8"),
    )


def _json(payload: object, status: int = 200) -> httpx.Response:
    return httpx.Response(
        status, headers={"content-type": "application/json"}, json=payload
    )


def test_any_public_page_is_read_over_plain_http() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "example.com"
        return _html(ARTICLE_HTML)

    with _client(handler) as client:
        outcome = extract_http_text(ARTICLE_URL, client=client)

    assert isinstance(outcome, HttpSuccess)
    assert outcome.source == "http"
    assert "Article title" in outcome.markdown
    assert outcome.requested_url == ARTICLE_URL


def test_short_post_uses_metadata_when_cleaning_is_empty() -> None:
    page = (
        "<html><head><title>someone on X</title>"
        '<meta property="og:title" content="Someone (@someone) on X">'
        '<meta property="og:description" content="Time to workout. #workout">'
        "</head><body><script>boot()</script></body></html>"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return _html(page)

    with _client(handler) as client:
        outcome = extract_http_text(X_URL, client=client)

    assert isinstance(outcome, HttpSuccess)
    assert outcome.title == "Someone (@someone) on X"
    assert outcome.markdown == "Time to workout. #workout"


def test_redirects_are_followed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/post":
            return httpx.Response(301, headers={"location": "/final"})
        return _html(ARTICLE_HTML)

    with _client(handler) as client:
        outcome = extract_http_text(ARTICLE_URL, client=client)

    assert isinstance(outcome, HttpSuccess)
    assert outcome.final_url == "https://example.com/final"


def test_private_destination_is_never_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(httpfetch, "is_public_http_url", lambda url: False)

    def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail("no request should be made for a private destination")

    with _client(handler) as client:
        outcome = extract_http_text("http://127.0.0.1:1/", client=client)

    assert isinstance(outcome, HttpFailure)
    assert outcome.error_code == "http_blocked_destination"


def test_invalid_url_is_rejected() -> None:
    outcome = extract_http_text("not a url")

    assert isinstance(outcome, HttpFailure)
    assert outcome.error_code == "http_invalid_url"


def test_blocked_page_is_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _html("<html><body>denied</body></html>", status=403)

    with _client(handler) as client:
        outcome = extract_http_text(ARTICLE_URL, client=client)

    assert isinstance(outcome, HttpFailure)
    assert outcome.error_code == "http_blocked"


def test_empty_page_is_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _html("<html><body><p>hi</p></body></html>")

    with _client(handler) as client:
        outcome = extract_http_text(ARTICLE_URL, client=client)

    assert isinstance(outcome, HttpFailure)
    assert outcome.error_code == "http_empty"


def test_reddit_falls_back_to_json_when_html_is_walled() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(".json"):
            return _json(
                [
                    {
                        "data": {
                            "children": [
                                {
                                    "data": {
                                        "title": "Python asyncio guide",
                                        "subreddit_name_prefixed": "r/Python",
                                        "author": "alice",
                                        "score": 42,
                                        "num_comments": 2,
                                        "created_utc": 1667000000,
                                        "permalink": (
                                            f"/r/Python/comments/{REDDIT_POST_ID}/"
                                            "python_async_guide/"
                                        ),
                                        "selftext": "A body about asyncio &amp; loops.",
                                        "url": "https://example.com/guide",
                                    }
                                }
                            ]
                        }
                    },
                    {
                        "data": {
                            "children": [
                                {
                                    "kind": "t1",
                                    "data": {
                                        "author": "bob",
                                        "score": 5,
                                        "body": "Great <b>writeup</b>",
                                    },
                                },
                                {"kind": "more", "data": {}},
                            ]
                        }
                    },
                ]
            )
        return _html("<html><body><script>challenge</script></body></html>")

    with _client(handler) as client:
        outcome = extract_http_text(REDDIT_URL, client=client)

    assert isinstance(outcome, HttpSuccess)
    assert outcome.source == "reddit_json"
    assert outcome.title == "Python asyncio guide"
    assert outcome.final_url.endswith("/python_async_guide/")
    assert "r/Python · u/alice · 42 points · 2 comments · 2022-10-28" in outcome.markdown
    assert "A body about asyncio & loops." in outcome.markdown
    assert "Link: https://example.com/guide" in outcome.markdown
    assert "- **u/bob** (5 points): Great writeup" in outcome.markdown


def test_reddit_json_block_is_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(".json"):
            return _html("<html><body>blocked</body></html>", status=403)
        return _html("<html><body><script>challenge</script></body></html>")

    with _client(handler) as client:
        outcome = extract_http_text(REDDIT_URL, client=client)

    assert isinstance(outcome, HttpFailure)
    assert outcome.error_code == "http_blocked"


def test_hacker_news_falls_back_to_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/item/8863.json"):
            return _json(
                {
                    "id": 8863,
                    "by": "dhouston",
                    "score": 104,
                    "descendants": 71,
                    "time": 1175714200,
                    "title": "My YC app: Dropbox",
                    "url": "http://www.getdropbox.com/u/2/screencast.html",
                    "kids": [9224],
                }
            )
        if path.endswith("/item/9224.json"):
            return _json({"id": 9224, "by": "pg", "text": "Nice &amp; fast."})
        return _html("<html><body>rate limited</body></html>", status=419)

    with _client(handler) as client:
        outcome = extract_http_text(HN_URL, client=client)

    assert isinstance(outcome, HttpSuccess)
    assert outcome.source == "hacker_news"
    assert outcome.title == "My YC app: Dropbox"
    assert "by dhouston · 104 points · 71 comments · 2007-04-04" in outcome.markdown
    assert "Link: http://www.getdropbox.com/u/2/screencast.html" in outcome.markdown
    assert "- **pg**: Nice & fast." in outcome.markdown
    assert outcome.final_url == "https://news.ycombinator.com/item?id=8863"


def test_missing_reddit_post_is_not_found() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(".json"):
            return _json({"error": 404}, status=404)
        return _html("<html><body><script>challenge</script></body></html>")

    with _client(handler) as client:
        outcome = extract_http_text(REDDIT_URL, client=client)

    assert isinstance(outcome, HttpFailure)
    assert outcome.error_code == "http_not_found"
