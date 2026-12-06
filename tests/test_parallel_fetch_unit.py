import threading
import time
from pathlib import Path
from uuid import uuid4

import pytest

from app.cleaner import CleanFailure, CleanSuccess
from app.domain_map import DomainMap
from app.fetcher import FetchFailure, FetchOutcome
from app.httpfetch import HttpFailure, HttpOutcome, HttpSuccess
from app.media import MediaFailure
from app.orchestrator import Orchestrator
from app.pipeline import (
    ExtractRequest,
    Fail,
    OrchestratorConfig,
    PipelineError,
    Transition,
)
from tests.test_utils import page_snapshot, read_trace_events, search_hit

A_URL = "https://a.example/one"
B_URL = "https://b.example/two"


def _config(**overrides: object) -> OrchestratorConfig:
    values: dict[str, object] = {
        "search_timeout_s": 3.0,
        "fetch_timeout_s": 2.0,
        "search_retries": 0,
        "fetch_retries": 0,
        "retry_backoff_s": 0.0,
        "page_delay_min_s": 0.0,
        "page_delay_max_s": 0.0,
        "http_text_enabled": False,
    }
    values.update(overrides)
    return OrchestratorConfig(**values)  # type: ignore[arg-type]


def _http_ok(url: str, markdown: str) -> HttpSuccess:
    return HttpSuccess(
        requested_url=url,
        final_url=url,
        title="Title",
        markdown=markdown,
        source="http",
    )


def _serve(monkeypatch: pytest.MonkeyPatch, hits: list[dict[str, object]]) -> None:
    monkeypatch.setattr(
        "app.orchestrator.fetch_search_response",
        lambda query, *, pageno=1, timeout_s=0.0: {"results": hits},
    )


def _two_hit_query() -> ExtractRequest:
    return ExtractRequest(query="q", max_results=2, max_pages=1)


def test_one_failed_page_does_not_sink_its_siblings(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, [search_hit(A_URL, "A"), search_hit(B_URL, "B")])

    def fake_fetch(url: str, *, total_timeout_s: float | None = None) -> FetchOutcome:
        if url == A_URL:
            return FetchFailure(url, "network_error", "Page could not be reached.")
        return page_snapshot(url)

    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)

    response = Orchestrator(_config()).run(uuid4(), _two_hit_query())

    assert response.outcome == "completed_with_errors"
    assert response.counts.selected == 2
    assert response.counts.extracted == 1
    assert response.counts.failed == 1
    assert [page.requested_url for page in response.pages] == [A_URL, B_URL]
    assert response.pages[0].error is not None
    assert response.pages[0].error.code == "network_error"
    assert response.pages[1].markdown.startswith("# Article title")


def test_an_unexpected_page_error_is_a_failed_page(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, [search_hit(A_URL, "A"), search_hit(B_URL, "B")])

    def fake_fetch(url: str, *, total_timeout_s: float | None = None) -> FetchOutcome:
        if url == B_URL:
            raise RuntimeError("transport blew up")
        return page_snapshot(url)

    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)

    request_id = uuid4()
    response = Orchestrator(_config()).run(request_id, _two_hit_query())

    assert response.outcome == "completed_with_errors"
    assert response.counts.failed == 1
    assert response.pages[1].error is not None
    assert response.pages[1].error.code == "internal_error"
    failures = [
        details
        for event, details in read_trace_events(trace_db, request_id)
        if event == "fetch.failed"
    ]
    assert [failure["ordinal"] for failure in failures] == [2]
    assert failures[0]["error_code"] == "internal_error"


def test_a_page_level_fail_is_not_discarded(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "app.orchestrator.extract_http_text",
        lambda url, *, timeout_s: _http_ok(url, "x" * 700),
    )
    monkeypatch.setattr(
        "app.orchestrator.http_finished",
        lambda state, action, outcome: Transition(
            state, Fail(PipelineError("page_broken", "broken", 502))
        ),
    )

    response = Orchestrator(_config(http_text_enabled=True)).run(
        uuid4(), ExtractRequest(url=A_URL)
    )

    assert response.outcome == "completed_with_errors"
    assert response.pages[0].error is not None
    assert response.pages[0].error.code == "page_broken"


def test_a_batch_hitting_the_request_deadline_is_a_504(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, [search_hit(A_URL, "A"), search_hit(B_URL, "B")])

    def slow_fetch(
        url: str, *, total_timeout_s: float | None = None
    ) -> FetchOutcome:
        time.sleep(0.15)
        return page_snapshot(url)

    monkeypatch.setattr("app.orchestrator.fetch_target_page", slow_fetch)

    request_id = uuid4()
    started_at = time.monotonic()
    try:
        with pytest.raises(PipelineError) as raised:
            Orchestrator(_config(request_timeout_s=0.05)).run(
                request_id, _two_hit_query()
            )
        assert time.monotonic() - started_at < 1.5
        assert raised.value.code == "request_timeout"
        assert raised.value.status_code == 504
        events = dict(read_trace_events(trace_db, request_id))
        assert events["request.failed"]["error_code"] == "request_timeout"
    finally:
        # Let the abandoned page tasks finish before the tracer closes.
        time.sleep(0.25)


def test_a_busy_domain_in_a_batch_is_a_504(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, [search_hit(A_URL, "A"), search_hit(B_URL, "B")])
    _, busy = DomainMap().lock_for(A_URL)
    busy.acquire()
    monkeypatch.setattr(
        "app.orchestrator.domain_map.lock_for", lambda url: ("busy.example", busy)
    )
    monkeypatch.setattr(
        "app.orchestrator.fetch_target_page",
        lambda *args, **kwargs: pytest.fail("the fetch must not run while busy"),
    )

    try:
        with pytest.raises(PipelineError) as raised:
            Orchestrator(_config(domain_wait_s=0.05)).run(uuid4(), _two_hit_query())
    finally:
        busy.release()

    assert raised.value.code == "domain_wait"
    assert raised.value.status_code == 504


def test_parallelism_of_one_still_returns_ordered_pages(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, [search_hit(A_URL, "A"), search_hit(B_URL, "B")])
    lock = threading.Lock()
    state = {"active": 0, "maximum": 0}

    def fake_fetch(url: str, *, total_timeout_s: float | None = None) -> FetchOutcome:
        with lock:
            state["active"] += 1
            state["maximum"] = max(state["maximum"], state["active"])
        time.sleep(0.02)
        with lock:
            state["active"] -= 1
        return page_snapshot(url)

    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)

    response = Orchestrator(_config(fetch_parallelism=1)).run(
        uuid4(), _two_hit_query()
    )

    assert state["maximum"] == 1
    assert [page.requested_url for page in response.pages] == [A_URL, B_URL]


def test_retries_are_per_page_and_keep_their_ordinal(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, [search_hit(A_URL, "A"), search_hit(B_URL, "B")])
    calls: dict[str, int] = {}
    lock = threading.Lock()

    def fake_fetch(url: str, *, total_timeout_s: float | None = None) -> FetchOutcome:
        with lock:
            calls[url] = calls.get(url, 0) + 1
            attempt = calls[url]
        if url == A_URL and attempt == 1:
            return FetchFailure(url, "network_error", "transient")
        return page_snapshot(url)

    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)

    request_id = uuid4()
    response = Orchestrator(_config(fetch_retries=1)).run(
        request_id, _two_hit_query()
    )

    assert calls == {A_URL: 2, B_URL: 1}
    assert response.outcome == "completed"
    retries = [
        details
        for event, details in read_trace_events(trace_db, request_id)
        if event == "retry.scheduled"
    ]
    assert retries == [{"stage": "fetch", "ordinal": 1, "attempt": 2}]


def test_http_failure_falls_back_to_the_browser_per_page(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, [search_hit(A_URL, "A"), search_hit(B_URL, "B")])

    def fake_http(url: str, **kwargs: object) -> HttpOutcome:
        if url == B_URL:
            return HttpFailure(url, "http_blocked", "refused")
        return _http_ok(url, "x" * 700)

    monkeypatch.setattr("app.orchestrator.extract_http_text", fake_http)
    monkeypatch.setattr(
        "app.orchestrator.fetch_target_page",
        lambda url, *, total_timeout_s=None: page_snapshot(url),
    )

    request_id = uuid4()
    response = Orchestrator(_config(http_text_enabled=True)).run(
        request_id, _two_hit_query()
    )

    assert response.counts.extracted == 2
    event_types = [event for event, _ in read_trace_events(trace_db, request_id)]
    assert event_types.count("http.completed") == 1
    assert event_types.count("http.failed") == 1
    assert event_types.count("fetch.completed") == 1


def test_thin_http_text_retries_as_transcription_within_the_page(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x_url = "https://x.com/someone/status/1"
    _serve(monkeypatch, [search_hit(x_url, "Thread")])
    monkeypatch.setattr(
        "app.orchestrator.extract_http_text",
        lambda url, *, timeout_s: _http_ok(url, "short caption"),
    )
    monkeypatch.setattr(
        "app.orchestrator.transcribe_media",
        lambda url, **kwargs: MediaFailure(url, "media_unavailable", "gone"),
    )

    response = Orchestrator(_config(http_text_enabled=True, stt_enabled=True)).run(
        uuid4(), ExtractRequest(query="q", max_results=1, max_pages=1)
    )

    page = response.pages[0]
    assert page.extraction_state == "extracted"
    assert page.markdown == "short caption"
    assert page.media is None


def test_a_clean_failure_fails_only_its_own_page(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, [search_hit(A_URL, "A"), search_hit(B_URL, "B")])
    monkeypatch.setattr(
        "app.orchestrator.fetch_target_page",
        lambda url, *, total_timeout_s=None: page_snapshot(url),
    )

    def fake_clean(html: str, url: str) -> CleanSuccess | CleanFailure:
        if url == B_URL:
            return CleanFailure("extraction_error", "Content extraction failed.")
        return CleanSuccess("# Article title", "extracted", len(html), 16)

    monkeypatch.setattr("app.orchestrator.clean_to_markdown", fake_clean)

    response = Orchestrator(_config()).run(uuid4(), _two_hit_query())

    assert response.counts.extracted == 1
    assert response.counts.failed == 1
    assert response.pages[1].error is not None
    assert response.pages[1].error.code == "extraction_error"


def test_batch_start_events_precede_completions_in_ordinal_order(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, [search_hit(A_URL, "A"), search_hit(B_URL, "B")])

    def fake_fetch(url: str, *, total_timeout_s: float | None = None) -> FetchOutcome:
        time.sleep(0.1 if url == A_URL else 0.0)
        return page_snapshot(url)

    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)

    request_id = uuid4()
    Orchestrator(_config()).run(request_id, _two_hit_query())

    events = [
        (event, details)
        for event, details in read_trace_events(trace_db, request_id)
        if not event.startswith("domain.")
    ]
    page_events = [
        (event, details)
        for event, details in events
        if event in ("fetch.started", "fetch.completed")
    ]
    assert [event for event, _ in page_events] == [
        "fetch.started",
        "fetch.started",
        "fetch.completed",
        "fetch.completed",
    ]
    assert [details["ordinal"] for event, details in page_events] == [1, 2, 1, 2]


def test_direct_url_through_the_batch_survives_a_transport_exception(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "app.orchestrator.fetch_target_page",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    response = Orchestrator(_config()).run(uuid4(), ExtractRequest(url=A_URL))

    assert response.outcome == "completed_with_errors"
    assert response.counts.selected == 1
    assert response.pages[0].requested_url == A_URL
    assert response.pages[0].error is not None
    assert response.pages[0].error.code == "internal_error"
