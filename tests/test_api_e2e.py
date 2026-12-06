import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, cast

import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

import app.fetcher as fetcher_module
from app.fetcher import Browser, PageSnapshot
from app.httpfetch import HttpFailure, HttpSuccess
from app.main import AppSettings, create_app
from app.orchestrator import QueueExpiredError, RequestQueue
from app.pipeline import (
    ExtractRequest,
    ExtractResponse,
    OrchestratorConfig,
)
from app.tracer import close_tracer
from tests.test_utils import (
    ARTICLE_HTML,
    headless_browser,
    read_trace_events,
    remove_sqlite_database,
)

API_KEY = "test-api-key"


@pytest.fixture(scope="module")
def e2e_browser(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Browser]:
    instance = headless_browser(
        tmp_path_factory.mktemp("api-chrome-profile"),
        settle_timeout_s=1.0,
    )
    original = fetcher_module._browser
    fetcher_module._browser = instance
    try:
        yield instance
    finally:
        fetcher_module._browser = original
        instance.close()


@contextmanager
def _running_client(
    tmp_path: Path, *, fetch_timeout_s: float = 10.0, http_text_enabled: bool = True
) -> Iterator[TestClient]:
    keys_file = tmp_path / "api_keys.txt"
    keys_file.write_text(f"# test keys\n{API_KEY}\n", encoding="utf-8")
    keys_file.chmod(0o600)
    db_path = tmp_path / "traces.sqlite3"
    settings = AppSettings(
        trace_db_path=db_path,
        api_keys_file=keys_file,
        queue_max_size=4,
        queue_wait_s=20.0,
        max_request_bytes=2000,
    )
    config = OrchestratorConfig(
        search_timeout_s=8.0,
        fetch_timeout_s=fetch_timeout_s,
        search_retries=0,
        fetch_retries=0,
        retry_backoff_s=0.0,
        page_delay_min_s=0.0,
        page_delay_max_s=0.0,
        http_text_enabled=http_text_enabled,
    )
    try:
        with TestClient(create_app(settings, config)) as test_client:
            yield test_client
    finally:
        close_tracer()
        remove_sqlite_database(db_path)


@pytest.fixture
def client(
    tmp_path: Path, e2e_browser: Browser
) -> Iterator[TestClient]:
    with _running_client(tmp_path) as test_client:
        yield test_client


@pytest.fixture
def impatient_client(
    tmp_path: Path, e2e_browser: Browser
) -> Iterator[TestClient]:
    """The same app, with a fetch budget shorter than the site's slow pages."""
    with _running_client(tmp_path, fetch_timeout_s=1.0) as test_client:
        yield test_client


def _headers(key: str | None = API_KEY) -> dict[str, str]:
    if key is None:
        return {}
    return {"Authorization": f"Bearer {key}"}


def _post(
    client: TestClient, payload: dict[str, object], key: str | None = API_KEY
) -> httpx.Response:
    content = payload.get("url", payload.get("query", ""))
    chat_payload: dict[str, object] = {
        "model": "test-model",
        "messages": [{"role": "user", "content": content}],
    }
    for field in ("max_results", "max_pages"):
        if field in payload:
            chat_payload[field] = payload[field]
    return cast(
        httpx.Response,
        client.post(
            "/v1/chat/completions", json=chat_payload, headers=_headers(key)
        ),
    )


def _request_id(response: httpx.Response) -> str:
    return response.headers["x-request-id"]


def _content(response: httpx.Response) -> str:
    body = cast(dict[str, Any], response.json())
    return cast(str, body["choices"][0]["message"]["content"])


def _events(
    client: TestClient, response: httpx.Response
) -> list[tuple[str, dict[str, Any]]]:
    return read_trace_events(_db_path(client), _request_id(response))


def _completed(
    events: list[tuple[str, dict[str, Any]]],
) -> dict[str, Any]:
    """The final request event, which is ``completed`` or ``completed_with_errors``."""
    for event, details in reversed(events):
        if event in ("request.completed", "request.completed_with_errors"):
            return cast(dict[str, Any], details)
    raise AssertionError("no request.completed event")


def _db_path(client: TestClient) -> Path:
    settings = cast(AppSettings, cast(Any, client.app).state.settings)
    return settings.trace_db_path


@asynccontextmanager
async def _openai_client(client: TestClient) -> AsyncIterator[AsyncOpenAI]:
    transport = httpx2.ASGITransport(app=cast(Any, client.app))
    async with httpx2.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as http_client:
        yield AsyncOpenAI(
            api_key=API_KEY,
            base_url="http://testserver/v1",
            http_client=http_client,
        )


def test_health_is_unauthenticated_and_traced(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    request_id = response.headers["x-request-id"]
    events = read_trace_events(_db_path(client), request_id)
    assert [event for event, _ in events] == ["api.ingress"]
    assert events[0][1]["path"] == "/health"


def test_missing_api_key_is_rejected_and_traced(client: TestClient) -> None:
    response = _post(client, {"url": "https://example.com/a"}, key=None)

    assert response.status_code == 401
    body = response.json()
    assert body["error"]["code"] == "unauthorized"
    assert body["error"]["type"] == "authentication_error"
    assert body["request_id"] == response.headers["x-request-id"]
    events = read_trace_events(_db_path(client), body["request_id"])
    assert [event for event, _ in events] == ["api.ingress", "api.auth_rejected"]


def test_invalid_api_key_is_rejected(client: TestClient) -> None:
    response = _post(client, {"url": "https://example.com/a"}, key="wrong")

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"model": "m", "messages": []},
        {"model": "m", "messages": [{"role": "user", "content": ""}]},
        {
            "model": "m",
            "messages": [
                {"role": "user", "content": [{"type": "image_url"}]}
            ],
        },
        {
            "model": "m",
            "messages": [{"role": "user", "content": "q"}],
            "max_results": 0,
        },
        {
            "model": "m",
            "messages": [{"role": "user", "content": "q"}],
            "max_pages": 11,
        },
    ],
)
def test_invalid_request_is_rejected(
    client: TestClient, payload: dict[str, object]
) -> None:
    response = client.post(
        "/v1/chat/completions", json=payload, headers=_headers()
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_validation_failure_is_traced(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions", json={}, headers=_headers()
    )

    request_id = response.json()["request_id"]
    events = read_trace_events(_db_path(client), request_id)
    assert [event for event, _ in events] == [
        "api.ingress",
        "api.auth_succeeded",
        "request.validation_failed",
    ]


def test_body_too_large_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        content=json.dumps(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "x" * 3000}],
            }
        ),
        headers={**_headers(), "Content-Type": "application/json"},
    )

    assert response.status_code == 413
    body = response.json()
    assert body["error"]["code"] == "request_too_large"
    assert body["error"]["type"] == "invalid_request_error"
    events = read_trace_events(_db_path(client), body["request_id"])
    assert [event for event, _ in events] == ["api.ingress", "request.rejected"]


def test_direct_article_end_to_end(
    client: TestClient, site: str
) -> None:
    response = _post(client, {"url": f"{site}/article"})

    assert response.status_code == 200
    assert "Article title" in _content(response)

    events = _events(client, response)
    event_types = [event for event, _ in events]
    assert event_types[:2] == ["api.ingress", "api.auth_succeeded"]
    assert event_types[2:5] == [
        "request.received",
        "request.dequeued",
        "request.started",
    ]
    assert event_types[-1] == "request.completed"
    assert "search." not in " ".join(event_types)
    assert "fetch.completed" in event_types
    assert "extraction.completed" in event_types
    completed = _completed(events)
    assert completed["outcome"] == "completed"
    assert completed["counts"] == {
        "selected": 1,
        "fetched": 1,
        "extracted": 1,
        "empty": 0,
        "failed": 0,
        "transcribed": 0,
    }


def test_openai_sdk_chat_completions_reads_url(
    client: TestClient, site: str
) -> None:
    async def create() -> Any:
        async with _openai_client(client) as sdk:
            return await sdk.chat.completions.create(
                model="openai/gpt-5.2:online",
                messages=[{"role": "user", "content": f"{site}/article"}],
            )

    completion = asyncio.run(create())

    assert completion.object == "chat.completion"
    assert completion.model == "openai/gpt-5.2:online"
    assert completion.choices[0].finish_reason == "stop"
    content = completion.choices[0].message.content
    assert content is not None
    assert "Article title" in content
    assert completion.usage is not None
    assert completion.usage.total_tokens == 0


@pytest.mark.parametrize("template", ["<{url}>", "{url}.", "({url})"])
def test_chat_urls_survive_chat_decoration(
    client: TestClient,
    site: str,
    monkeypatch: pytest.MonkeyPatch,
    template: str,
) -> None:
    request_queue = cast(RequestQueue, cast(Any, client.app).state.request_queue)
    captured: dict[str, ExtractRequest] = {}

    def capture(request_id: object, payload: ExtractRequest) -> ExtractResponse:
        captured["payload"] = payload
        return ExtractResponse(request_id=str(request_id), outcome="completed")

    monkeypatch.setattr(request_queue, "submit", capture)
    message = template.format(url=f"{site}/article")
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": message}],
        },
        headers=_headers(),
    )

    assert response.status_code == 200
    assert captured["payload"].url == f"{site}/article"
    assert captured["payload"].query is None


def test_openai_sdk_chat_completions_reads_query(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    request_queue = cast(RequestQueue, cast(Any, client.app).state.request_queue)
    captured: dict[str, ExtractRequest] = {}

    def capture(request_id: object, payload: ExtractRequest) -> ExtractResponse:
        captured["payload"] = payload
        return ExtractResponse(request_id=str(request_id), outcome="completed")

    monkeypatch.setattr(request_queue, "submit", capture)

    async def create() -> Any:
        async with _openai_client(client) as sdk:
            return await sdk.chat.completions.with_raw_response.create(
                model="openai/gpt-5.2:online",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "What are today's top tech news stories?"
                                ),
                            }
                        ],
                    }
                ],
            )

    raw = asyncio.run(create())

    assert raw.http_response.status_code == 200
    body = raw.parse(to=dict)
    assert set(body) == {
        "id",
        "object",
        "created",
        "model",
        "choices",
        "usage",
    }
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == ""
    assert captured["payload"].query == (
        "What are today's top tech news stories?"
    )
    assert captured["payload"].url is None


def test_redirect_reports_final_url(client: TestClient, site: str) -> None:
    response = _post(client, {"url": f"{site}/redirect"})

    assert response.status_code == 200
    events = dict(_events(client, response))
    fetch = events["fetch.completed"]
    assert fetch["requested_url"] == f"{site}/redirect"
    assert fetch["final_url"] == f"{site}/article"
    assert events["extraction.completed"]["extraction_state"] == "extracted"


def test_empty_page_reports_empty(client: TestClient, site: str) -> None:
    response = _post(client, {"url": f"{site}/empty"})

    assert response.status_code == 200
    assert _content(response) == ""
    events = _events(client, response)
    completed = _completed(events)
    assert completed["outcome"] == "completed"
    assert dict(events)["extraction.completed"]["extraction_state"] == "empty"
    assert completed["counts"]["empty"] == 1


def test_http_error_page_is_still_extracted(
    client: TestClient, site: str
) -> None:
    response = _post(client, {"url": f"{site}/missing"})

    assert response.status_code == 200
    events = _events(client, response)
    completed = _completed(events)
    assert completed["outcome"] == "completed"
    assert dict(events)["fetch.completed"]["status_code"] == 404
    assert completed["counts"]["failed"] == 0


def test_non_html_fails_the_page(client: TestClient, site: str) -> None:
    response = _post(client, {"url": f"{site}/pdf"})

    assert response.status_code == 200
    assert _content(response) == ""
    events = _events(client, response)
    completed = _completed(events)
    assert completed["outcome"] == "completed_with_errors"
    assert completed["counts"]["failed"] == 1
    fetch_failures = [
        details for event, details in events if event == "fetch.failed"
    ]
    assert fetch_failures[0]["error_code"] == "unsupported_content_type"


def test_blocked_destination_fails_the_page(client: TestClient) -> None:
    response = _post(client, {"url": "http://169.254.169.254/"})

    assert response.status_code == 200
    events = _events(client, response)
    assert _completed(events)["outcome"] == "completed_with_errors"
    codes = [
        details.get("error_code")
        for event, details in events
        if event in ("http.failed", "fetch.failed")
    ]
    assert "blocked_destination" in codes


def test_network_error_fails_the_page(client: TestClient) -> None:
    response = _post(client, {"url": "http://127.0.0.1:1/"})

    assert response.status_code == 200
    events = _events(client, response)
    assert _completed(events)["outcome"] == "completed_with_errors"
    codes = [
        details.get("error_code")
        for event, details in events
        if event in ("http.failed", "fetch.failed")
    ]
    assert "network_error" in codes


def test_redirect_loop_fails_the_page(client: TestClient, site: str) -> None:
    response = _post(client, {"url": f"{site}/redirect-loop"})

    assert response.status_code == 200
    events = _events(client, response)
    assert _completed(events)["outcome"] == "completed_with_errors"
    codes = [
        details.get("error_code")
        for event, details in events
        if event in ("http.failed", "fetch.failed")
    ]
    assert "redirect_error" in codes


def test_challenge_warning_is_preserved(client: TestClient, site: str) -> None:
    response = _post(client, {"url": f"{site}/challenge"})

    assert response.status_code == 200
    events = dict(_events(client, response))
    assert "possible_challenge" in events["fetch.completed"]["warnings"]


def test_oversized_page_fails_the_page(client: TestClient, site: str) -> None:
    response = _post(client, {"url": f"{site}/large"})

    assert response.status_code == 200
    events = _events(client, response)
    assert _completed(events)["outcome"] == "completed_with_errors"
    codes = [
        details.get("error_code")
        for event, details in events
        if event in ("http.failed", "fetch.failed")
    ]
    assert "response_too_large" in codes


def test_search_mode_end_to_end(client: TestClient) -> None:
    response = _post(
        client,
        {"query": "python", "max_results": 1, "max_pages": 1},
    )

    assert response.status_code == 200
    assert isinstance(_content(response), str)
    events = _events(client, response)
    event_types = [event for event, _ in events]
    assert "search.started" in event_types
    assert "search.completed" in event_types
    assert "normalization.completed" in event_types
    started = dict(events)["request.started"]
    assert started["mode"] == "query"
    assert started["max_results"] == 1
    assert _completed(events)["counts"]["selected"] == 1


def test_unknown_route_uses_error_envelope(client: TestClient) -> None:
    response = client.get("/nope", headers=_headers())

    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "not_found"
    assert body["error"]["type"] == "not_found_error"
    assert body["request_id"] == response.headers["x-request-id"]


def test_trace_outage_returns_503(client: TestClient) -> None:
    close_tracer()

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "trace_unavailable"
    assert response.json()["error"]["type"] == "server_error"


def test_queue_timeout_returns_504(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    request_queue = cast(RequestQueue, cast(Any, client.app).state.request_queue)

    def expire(*args: object, **kwargs: object) -> None:
        raise QueueExpiredError("simulated queue timeout")

    monkeypatch.setattr(request_queue, "submit", expire)

    response = _post(client, {"url": "https://example.com/a"})

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "queue_timeout"
    assert response.json()["error"]["type"] == "server_error"


X_URL = "https://x.com/someone/status/123"


def test_http_text_url_is_read_without_the_browser(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_http(url: str, **kwargs: object) -> HttpSuccess:
        body = "The whole thread, read over plain HTTP. " * 20
        return HttpSuccess(
            requested_url=url,
            final_url="https://x.com/Someone/status/123",
            title="Someone on X",
            markdown=f"# Someone on X\n\n{body}",
            source="http",
        )

    def fail_fetch(*args: object, **kwargs: object) -> object:
        pytest.fail("the browser should not run when plain HTTP has the text")

    monkeypatch.setattr("app.orchestrator.extract_http_text", fake_http)
    monkeypatch.setattr("app.orchestrator.fetch_target_page", fail_fetch)

    response = _post(client, {"url": X_URL})

    assert response.status_code == 200
    assert "The whole thread" in _content(response)
    events = _events(client, response)
    event_types = [event for event, _ in events]
    assert "http.completed" in event_types
    assert "fetch.started" not in event_types
    assert dict(events)["request.started"]["url"] == X_URL
    assert _completed(events)["counts"]["extracted"] == 1


def test_http_failure_falls_back_to_the_browser(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def blocked(url: str, **kwargs: object) -> HttpFailure:
        return HttpFailure(url, "http_blocked", "refused")

    def fake_fetch(
        url: str, *, total_timeout_s: float | None = None
    ) -> PageSnapshot:
        return PageSnapshot(
            requested_url=url,
            final_url=url,
            title="Article",
            status_code=200,
            content_type="text/html",
            raw_page_html=ARTICLE_HTML,
            render_state="complete",
        )

    monkeypatch.setattr("app.orchestrator.extract_http_text", blocked)
    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)

    response = _post(client, {"url": X_URL})

    assert response.status_code == 200
    assert "Article title" in _content(response)
    events = _events(client, response)
    event_types = [event for event, _ in events]
    assert "http.failed" in event_types
    assert "fetch.completed" in event_types
    assert _completed(events)["counts"]["extracted"] == 1


def test_page_that_outlives_its_fetch_budget_still_returns(
    impatient_client: TestClient, site: str
) -> None:
    """A transport that answers late answered: keep the page, mark it partial.

    ``/never-settles`` renders, but its DOM keeps changing, so the browser polls
    until its budget is gone and then reports what it has. That report lands just
    after the fetch budget, and it is still the page's real outcome.
    """
    response = _post(impatient_client, {"url": f"{site}/never-settles"})

    assert response.status_code == 200
    events = _events(impatient_client, response)
    fetch = dict(events)["fetch.completed"]
    assert fetch["requested_url"] == f"{site}/never-settles"
    assert fetch["render_state"] == "partial"
    assert "render_timeout" in fetch["warnings"]
    assert _completed(events)["counts"]["failed"] == 0


def test_explicit_fetch_budget_overrides_browser_fallback(
    tmp_path: Path,
    site: str,
    e2e_browser: Browser,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The request's budget is authoritative; the browser default only fills gaps."""
    monkeypatch.setattr(e2e_browser, "_total_timeout_s", 0.2)
    with _running_client(tmp_path, http_text_enabled=False) as scoped_client:
        response = _post(scoped_client, {"url": f"{site}/slow"})

    assert response.status_code == 200
    assert "Article title" in _content(response)


def test_multi_page_answer_heads_each_page_with_title_and_url(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    hits = [
        {"title": "First", "url": "https://example.com/first", "content": "first"},
        {"title": "Second", "url": "https://example.com/second", "content": "second"},
    ]
    monkeypatch.setattr(
        "app.orchestrator.fetch_search_response",
        lambda query, *, pageno=1, timeout_s=0.0: {"results": hits},
    )

    def fake_http(url: str, **kwargs: object) -> HttpSuccess:
        name = url.rsplit("/", 1)[-1]
        return HttpSuccess(
            requested_url=url,
            final_url=url,
            title=f"{name} page",
            markdown=f"{name} body",
            source="http",
        )

    monkeypatch.setattr("app.orchestrator.extract_http_text", fake_http)

    response = _post(
        client, {"query": "q", "max_results": 2, "max_pages": 1}
    )

    assert response.status_code == 200
    assert _content(response) == (
        "## first page\nhttps://example.com/first\n\nfirst body\n\n"
        "## second page\nhttps://example.com/second\n\nsecond body"
    )


def test_inflected_query_terms_still_select_the_result(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``transformers`` has to match a result that only says ``transformer``."""

    def fake_search(
        query: str, pageno: int = 1, timeout_s: float = 15.0
    ) -> dict[str, object]:
        if pageno != 1:
            return {"results": []}
        return {
            "results": [
                {
                    "title": "Transformer - Wikipedia",
                    "url": "https://en.wikipedia.org/wiki/Transformer",
                    "content": (
                        "A transformer is a deep learning architecture that "
                        "learns context through attention."
                    ),
                    "engines": ["wikipedia"],
                    "category": "general",
                    "score": 1.0,
                }
            ]
        }

    def fake_http(url: str, **kwargs: object) -> HttpSuccess:
        return HttpSuccess(
            requested_url=url,
            final_url=url,
            title="Transformer",
            markdown="# Transformer\n\n" + "Attention over sequences. " * 20,
            source="http",
        )

    monkeypatch.setattr("app.orchestrator.fetch_search_response", fake_search)
    monkeypatch.setattr("app.orchestrator.extract_http_text", fake_http)

    response = _post(
        client,
        {"query": "how do transformers work", "max_results": 1, "max_pages": 1},
    )

    assert response.status_code == 200
    events = _events(client, response)
    normalization = dict(events)["normalization.completed"]
    assert normalization["low_value_count"] == 0
    assert normalization["selected_count"] == 1
    assert "Attention over sequences." in _content(response)


def test_validation_failure_trace_names_the_failing_field(
    client: TestClient,
) -> None:
    response = client.post(
        "/v1/chat/completions", json={"messages": []}, headers=_headers()
    )

    assert response.status_code == 400
    events = read_trace_events(_db_path(client), response.json()["request_id"])
    validation_errors = dict(events)["request.validation_failed"]["errors"]
    assert [error["field"] for error in validation_errors] == ["messages"]
    assert validation_errors[0]["reason"]
    assert validation_errors[0]["message"]
