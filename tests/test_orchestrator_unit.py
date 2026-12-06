import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import cast
from uuid import UUID, uuid4

import pytest

from app.deadlines import DeadlineController
from app.domain_map import DomainMap
from app.cleaner import CleanFailure
from app.fetcher import FetchFailure, FetchOutcome
from app.orchestrator import (
    Orchestrator,
    QueueExpiredError,
    QueueFullError,
    QueueStoppedError,
    RequestDeadlineError,
    RequestQueue,
)
from app.pipeline import (
    ExtractRequest,
    ExtractResponse,
    OrchestratorConfig,
    PipelineError,
)
from app.relevance import RelevanceFailure, RelevanceSelection
from app.search import SearchError
from tests.test_utils import page_snapshot, read_trace_events, search_hit


def _config(**overrides: object) -> OrchestratorConfig:
    values: dict[str, object] = {
        "search_timeout_s": 3.0,
        "fetch_timeout_s": 4.0,
        "search_retries": 0,
        "fetch_retries": 0,
        "retry_backoff_s": 0.0,
        "page_delay_min_s": 0.0,
        "page_delay_max_s": 0.0,
        "http_text_enabled": False,
    }
    values.update(overrides)
    return OrchestratorConfig(**values)  # type: ignore[arg-type]


def test_query_paginates_dedupes_and_cleans(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    search_calls: list[tuple[str, int, float]] = []
    fetch_calls: list[tuple[str, float | None]] = []
    pages = {
        1: [search_hit("https://example.com/a", "A")],
        2: [search_hit("https://example.com/a", "A"), search_hit("https://example.com/b", "B")],
    }

    def fake_search(
        query: str, *, pageno: int = 1, timeout_s: float = 0.0
    ) -> dict[str, object]:
        search_calls.append((query, pageno, timeout_s))
        return {"results": pages[pageno]}

    def fake_fetch(
        url: str, *, total_timeout_s: float | None = None
    ) -> FetchOutcome:
        fetch_calls.append((url, total_timeout_s))
        return page_snapshot(url)

    monkeypatch.setattr("app.orchestrator.fetch_search_response", fake_search)
    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)

    request_id = uuid4()
    response = Orchestrator(_config()).run(
        request_id,
        ExtractRequest(query=" query ", max_results=2, max_pages=3),
    )

    assert [call[1] for call in search_calls] == [1, 2]
    assert search_calls[0][0] == "query"
    assert all(0 < call[2] <= 3.0 for call in search_calls)
    assert [call[0] for call in fetch_calls] == [
        "https://example.com/a",
        "https://example.com/b",
    ]
    assert all(call[1] is not None and 0 < call[1] <= 4.0 for call in fetch_calls)
    assert response.outcome == "completed"
    assert response.counts.selected == 2
    assert response.counts.fetched == 2
    assert response.counts.extracted == 2
    assert response.pages[0].markdown.startswith("# Article title")
    events = [event for event, _ in read_trace_events(trace_db, request_id)]
    assert [event for event in events if not event.startswith("domain.")] == [
        "request.started",
        "search.started",
        "search.completed",
        "normalization.started",
        "normalization.completed",
        "search.started",
        "search.completed",
        "normalization.started",
        "normalization.completed",
        "fetch.started",
        "fetch.started",
        "fetch.completed",
        "extraction.started",
        "extraction.completed",
        "fetch.completed",
        "extraction.started",
        "extraction.completed",
        "request.completed",
    ]
    assert events.count("domain.wait") == 2
    assert events.count("domain.acquired") == 2
    assert events.count("domain.released") == 2


def test_metadata_filter_drops_auth_page_before_relevance_or_fetch(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "app.orchestrator.fetch_search_response",
        lambda query, *, pageno=1, timeout_s=0.0: {
            "results": [
                search_hit("https://example.org/start", "Sign in - Example")
            ]
        },
    )
    monkeypatch.setattr(
        "app.orchestrator.fetch_target_page",
        lambda *args, **kwargs: pytest.fail("filtered URL must not be fetched"),
    )
    monkeypatch.setattr(
        "app.orchestrator.select_relevant_hits",
        lambda *args, **kwargs: pytest.fail("no candidates should reach the LLM"),
    )

    request_id = uuid4()
    result = Orchestrator(_config(llm_filter_enabled=True)).run(
        request_id, ExtractRequest(query="q", max_results=1, max_pages=1)
    )

    assert result.counts.selected == 0
    normalization = dict(read_trace_events(trace_db, request_id))["normalization.completed"]
    assert normalization["low_value_count"] == 1


def test_filtered_search_page_backfills_from_next_page(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[int] = []

    def fake_search(
        query: str, *, pageno: int = 1, timeout_s: float = 0.0
    ) -> dict[str, object]:
        attempts.append(pageno)
        title = "Sign in" if pageno == 1 else "FLOPs compute report"
        return {"results": [search_hit(f"https://example.org/page-{pageno}", title)]}

    monkeypatch.setattr("app.orchestrator.fetch_search_response", fake_search)
    fetched: list[str] = []

    def fake_fetch(url: str, *, total_timeout_s: float | None = None) -> FetchOutcome:
        fetched.append(url)
        return page_snapshot(url)

    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)
    response = Orchestrator(_config()).run(
        uuid4(),
        ExtractRequest(query="FLOPs compute", max_results=1, max_pages=2),
    )

    assert attempts == [1, 2]
    assert fetched == ["https://example.org/page-2"]
    assert response.counts.selected == 1
def test_search_retries_retryable_failure(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[int] = []

    def fake_search(
        query: str, *, pageno: int = 1, timeout_s: float = 0.0
    ) -> dict[str, object]:
        attempts.append(pageno)
        if len(attempts) < 3:
            raise SearchError("temporary", retryable=True)
        return {"results": [search_hit("https://example.com/a", "A")]}

    monkeypatch.setattr("app.orchestrator.fetch_search_response", fake_search)
    monkeypatch.setattr(
        "app.orchestrator.fetch_target_page",
        lambda url, *, total_timeout_s=None: page_snapshot(url),
    )

    request_id = uuid4()
    response = Orchestrator(_config(search_retries=2)).run(
        request_id, ExtractRequest(query="q", max_results=1, max_pages=1)
    )

    assert attempts == [1, 1, 1]
    assert response.outcome == "completed"
    events = read_trace_events(trace_db, request_id)
    retry_events = [details for event, details in events if event == "retry.scheduled"]
    assert retry_events == [
        {"stage": "search", "page": 1, "attempt": 2},
        {"stage": "search", "page": 1, "attempt": 3},
    ]


def test_search_nonretryable_failure_does_not_retry(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[int] = []

    def fake_search(
        query: str, *, pageno: int = 1, timeout_s: float = 0.0
    ) -> dict[str, object]:
        attempts.append(pageno)
        raise SearchError("bad response", retryable=False)

    monkeypatch.setattr("app.orchestrator.fetch_search_response", fake_search)

    request_id = uuid4()
    with pytest.raises(PipelineError) as raised:
        Orchestrator(_config(search_retries=2)).run(
            request_id, ExtractRequest(query="q", max_results=1, max_pages=1)
        )

    assert raised.value.code == "search_failed"
    assert raised.value.status_code == 502
    assert attempts == [1]
    events = read_trace_events(trace_db, request_id)
    assert [event for event, _ in events] == [
        "request.started",
        "search.started",
        "search.failed",
        "request.failed",
    ]


def test_normalization_failure_is_reported(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "app.orchestrator.fetch_search_response",
        lambda query, *, pageno=1, timeout_s=0.0: {"results": "bad"},
    )

    request_id = uuid4()
    with pytest.raises(PipelineError) as raised:
        Orchestrator(_config()).run(
            request_id, ExtractRequest(query="q", max_results=1, max_pages=1)
        )

    assert raised.value.code == "normalization_failed"
    events = read_trace_events(trace_db, request_id)
    assert [event for event, _ in events] == [
        "request.started",
        "search.started",
        "search.completed",
        "normalization.started",
        "normalization.failed",
        "request.failed",
    ]


def test_fetch_retries_retryable_failure(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcomes: list[FetchOutcome] = [
        FetchFailure("https://example.com/a", "network_error", "Page could not be reached."),
        page_snapshot("https://example.com/a"),
    ]
    attempts: list[str] = []

    def fake_fetch(
        url: str, *, total_timeout_s: float | None = None
    ) -> FetchOutcome:
        attempts.append(url)
        return outcomes.pop(0)

    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)

    request_id = uuid4()
    response = Orchestrator(_config(fetch_retries=1)).run(
        request_id, ExtractRequest(url="https://example.com/a")
    )

    assert attempts == ["https://example.com/a", "https://example.com/a"]
    assert response.outcome == "completed"
    retry_events = [
        details
        for event, details in read_trace_events(trace_db, request_id)
        if event == "retry.scheduled"
    ]
    assert retry_events == [{"stage": "fetch", "ordinal": 1, "attempt": 2}]


def test_nonretryable_fetch_failure_is_not_retried(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[str] = []

    def fake_fetch(
        url: str, *, total_timeout_s: float | None = None
    ) -> FetchOutcome:
        attempts.append(url)
        return FetchFailure(url, "unsupported_content_type", "Main document is not HTML.")

    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)

    request_id = uuid4()
    response = Orchestrator(_config(fetch_retries=2)).run(
        request_id, ExtractRequest(url="https://example.com/a")
    )

    assert attempts == ["https://example.com/a"]
    assert response.outcome == "completed_with_errors"
    assert response.counts.failed == 1
    assert response.pages[0].error is not None
    assert response.pages[0].error.code == "unsupported_content_type"
    assert [event for event, _ in read_trace_events(trace_db, request_id)][-2:] == [
        "fetch.failed",
        "request.completed_with_errors",
    ]


def test_clean_failure_is_reported(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "app.orchestrator.fetch_target_page",
        lambda url, *, total_timeout_s=None: page_snapshot(url),
    )
    monkeypatch.setattr(
        "app.orchestrator.clean_to_markdown",
        lambda html, url: CleanFailure("extraction_error", "Content extraction failed."),
    )

    request_id = uuid4()
    response = Orchestrator(_config()).run(
        request_id, ExtractRequest(url="https://example.com/a")
    )

    assert response.outcome == "completed_with_errors"
    assert response.counts.failed == 1
    assert response.pages[0].extraction_state == "failed"
    assert response.pages[0].error is not None
    events = read_trace_events(trace_db, request_id)
    assert [event for event, _ in events][-3:] == [
        "extraction.started",
        "extraction.failed",
        "request.completed_with_errors",
    ]


def test_no_hits_stops_after_first_page(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[int] = []

    def fake_search(
        query: str, *, pageno: int = 1, timeout_s: float = 0.0
    ) -> dict[str, object]:
        attempts.append(pageno)
        return {"results": []}

    monkeypatch.setattr("app.orchestrator.fetch_search_response", fake_search)

    response = Orchestrator(_config()).run(
        uuid4(), ExtractRequest(query="q", max_results=3, max_pages=3)
    )

    assert attempts == [1]
    assert response.outcome == "completed"
    assert response.pages == []
    assert response.counts.selected == 0


def test_invalid_request_is_rejected_before_work(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "app.orchestrator.fetch_target_page",
        lambda url, *, total_timeout_s=None: pytest.fail("fetch should not run"),
    )

    request_id = uuid4()
    with pytest.raises(PipelineError) as raised:
        Orchestrator(_config()).run(request_id, ExtractRequest())

    assert raised.value.status_code == 400
    assert read_trace_events(trace_db, request_id) == []


class _SlowOrchestrator:
    def __init__(self, delay_s: float = 0.4) -> None:
        self._delay_s = delay_s

    def run(
        self,
        request_id: UUID,
        request: ExtractRequest,
        deadlines: DeadlineController | None = None,
    ) -> ExtractResponse:
        time.sleep(self._delay_s)
        return ExtractResponse(request_id=str(request_id), outcome="completed")


def test_global_deadline_truncates_an_oversized_stage_budget(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def slow_search(
        query: str, *, pageno: int = 1, timeout_s: float = 0.0
    ) -> dict[str, object]:
        time.sleep(0.3)
        return {"results": []}

    monkeypatch.setattr("app.orchestrator.fetch_search_response", slow_search)

    request_id = uuid4()
    started_at = time.monotonic()
    with pytest.raises(PipelineError) as raised:
        Orchestrator(_config(search_timeout_s=5.0, request_timeout_s=0.1)).run(
            request_id, ExtractRequest(query="q", max_results=1, max_pages=1)
        )

    assert raised.value.code == "request_timeout"
    assert time.monotonic() - started_at < 1.0
    assert [event for event, _ in read_trace_events(trace_db, request_id)][-1] == (
        "request.failed"
    )


def test_domain_map_normalizes_host_and_separates_other_hosts() -> None:
    domains = DomainMap()
    name, first = domains.lock_for("https://www.example.com/a")
    same_name, same = domains.lock_for("https://example.com/b")
    other_name, other = domains.lock_for("https://other.example.com/a")

    assert name == same_name == "example.com"
    assert first is same
    assert other_name == "other.example.com"
    assert other is not first


def test_queue_runs_one_request_at_a_time(trace_db: Path) -> None:
    active = 0
    maximum = 0
    lock = threading.Lock()

    class SerialOrchestrator:
        def run(
            self,
            request_id: UUID,
            request: ExtractRequest,
            deadlines: DeadlineController | None = None,
        ) -> ExtractResponse:
            nonlocal active, maximum
            with lock:
                active += 1
                maximum = max(maximum, active)
            time.sleep(0.15)
            with lock:
                active -= 1
            return ExtractResponse(request_id=str(request_id), outcome="completed")

    request_queue = RequestQueue(
        cast(Orchestrator, SerialOrchestrator()), max_size=2, wait_s=5.0
    )
    request_queue.start()
    results: list[ExtractResponse] = []
    threads = [
        threading.Thread(
            target=lambda: results.append(
                request_queue.submit(
                    uuid4(), ExtractRequest(url="https://example.com/article")
                )
            )
        )
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    request_queue.stop()

    assert all(not thread.is_alive() for thread in threads)
    assert len(results) == 2
    assert maximum == 1


def test_queue_expiry_cancels_waiting_request(trace_db: Path) -> None:
    request_queue = RequestQueue(
        cast(Orchestrator, _SlowOrchestrator()), max_size=2, wait_s=0.15
    )
    request_queue.start()
    first_result: list[ExtractResponse] = []

    def submit_first() -> None:
        first_result.append(
            request_queue.submit(
                uuid4(), ExtractRequest(url="https://example.com/first")
            )
        )

    first = threading.Thread(target=submit_first)
    first.start()
    time.sleep(0.05)
    second_id = uuid4()
    try:
        with pytest.raises(QueueExpiredError):
            request_queue.submit(
                second_id, ExtractRequest(url="https://example.com/second")
            )
    finally:
        first.join(timeout=3)
        request_queue.stop()

    assert not first.is_alive()
    assert len(first_result) == 1
    events = read_trace_events(trace_db, second_id)
    assert [event for event, _ in events] == [
        "request.received",
        "request.cancelled",
    ]
    assert events[1][1]["reason"] == "queue_expired"
    assert events[1][1]["mode"] == "url"


def test_queue_full_is_reported(trace_db: Path) -> None:
    request_queue = RequestQueue(
        cast(Orchestrator, _SlowOrchestrator(delay_s=0.5)),
        max_size=1,
        wait_s=2.0,
    )
    request_queue.start()
    results: list[ExtractResponse] = []

    def submit(request_id: UUID) -> None:
        results.append(
            request_queue.submit(request_id, ExtractRequest(url="https://example.com/a"))
        )

    first = threading.Thread(target=submit, args=(uuid4(),))
    first.start()
    time.sleep(0.1)
    second = threading.Thread(target=submit, args=(uuid4(),))
    second.start()
    time.sleep(0.1)
    try:
        with pytest.raises(QueueFullError):
            request_queue.submit(
                uuid4(), ExtractRequest(url="https://example.com/third")
            )
    finally:
        first.join(timeout=3)
        second.join(timeout=3)
        request_queue.stop()

    assert not first.is_alive()
    assert not second.is_alive()
    assert len(results) == 2


def test_queue_runs_worker_shutdown_callback(trace_db: Path) -> None:
    called: list[bool] = []
    request_queue = RequestQueue(
        cast(Orchestrator, _SlowOrchestrator(delay_s=0.0)),
        max_size=1,
        wait_s=1.0,
        on_worker_stop=lambda: called.append(True),
    )
    request_queue.start()

    request_queue.stop()

    assert called == [True]


def test_queue_stop_rejects_and_traces_queued_requests(trace_db: Path) -> None:
    request_queue = RequestQueue(
        cast(Orchestrator, _SlowOrchestrator(delay_s=0.4)),
        max_size=4,
        wait_s=5.0,
    )
    request_queue.start()
    first_id, queued_id = uuid4(), uuid4()
    first_result: list[ExtractResponse] = []
    queued_errors: list[BaseException] = []

    def run_first() -> None:
        first_result.append(
            request_queue.submit(first_id, ExtractRequest(url="https://example.com/a"))
        )

    def run_queued() -> None:
        try:
            request_queue.submit(
                queued_id, ExtractRequest(url="https://example.com/b")
            )
        except BaseException as exc:  # noqa: BLE001 - captured for the assertion
            queued_errors.append(exc)

    first = threading.Thread(target=run_first)
    first.start()
    time.sleep(0.05)
    queued = threading.Thread(target=run_queued)
    queued.start()
    time.sleep(0.05)
    try:
        request_queue.stop()
    finally:
        first.join(timeout=3)
        queued.join(timeout=3)

    assert not first.is_alive()
    assert not queued.is_alive()
    assert len(first_result) == 1
    assert isinstance(queued_errors[0], QueueStoppedError)
    events = read_trace_events(trace_db, queued_id)
    assert [event for event, _ in events] == [
        "request.received",
        "request.cancelled",
    ]
    assert events[-1][1]["reason"] == "shutdown"
    assert events[-1][1]["mode"] == "url"


def test_active_job_waits_past_queue_deadline(trace_db: Path) -> None:
    request_queue = RequestQueue(
        cast(Orchestrator, _SlowOrchestrator(delay_s=0.3)),
        max_size=1,
        wait_s=0.1,
    )
    request_queue.start()
    try:
        response = request_queue.submit(
            uuid4(), ExtractRequest(url="https://example.com/a")
        )
    finally:
        request_queue.stop()

    assert response.outcome == "completed"


def test_request_deadline_is_traced(trace_db: Path) -> None:
    request_id = uuid4()
    request_queue = RequestQueue(
        cast(Orchestrator, _SlowOrchestrator(delay_s=0.3)),
        max_size=1,
        wait_s=1.0,
        request_timeout_s=0.1,
    )
    request_queue.start()
    try:
        with pytest.raises(RequestDeadlineError):
            request_queue.submit(
                request_id, ExtractRequest(query="private token=secret")
            )
    finally:
        request_queue.stop()

    events = read_trace_events(trace_db, request_id)
    assert events[0][0] == "request.received"
    assert events[0][1]["mode"] == "query"
    assert "token=[redacted]" in events[0][1]["input"]
    assert events[-1][1]["reason"] == "request_deadline"


def test_search_pages_dedupe_equivalent_urls(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pages = {
        1: [search_hit("https://example.com/a", "A")],
        2: [
            search_hit("https://example.com/a/", "A again"),
            search_hit("https://example.com/b", "B"),
        ],
    }
    monkeypatch.setattr(
        "app.orchestrator.fetch_search_response",
        lambda query, *, pageno=1, timeout_s=0.0: {"results": pages[pageno]},
    )
    fetch_calls: list[str] = []

    def fake_fetch(
        url: str, *, total_timeout_s: float | None = None
    ) -> FetchOutcome:
        fetch_calls.append(url)
        return page_snapshot(url)

    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)

    response = Orchestrator(_config()).run(
        uuid4(), ExtractRequest(query="q", max_results=3, max_pages=2)
    )

    assert fetch_calls == ["https://example.com/a", "https://example.com/b"]
    assert response.counts.selected == 2


def test_busy_domain_fails_with_a_typed_domain_wait(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, busy = DomainMap().lock_for("https://example.com/a")
    busy.acquire()
    monkeypatch.setattr(
        "app.orchestrator.domain_map.lock_for", lambda url: ("example.com", busy)
    )
    monkeypatch.setattr(
        "app.orchestrator.fetch_target_page",
        lambda *args, **kwargs: pytest.fail("the fetch must not run while busy"),
    )

    request_id = uuid4()
    started = time.monotonic()
    try:
        with pytest.raises(PipelineError) as raised:
            Orchestrator(_config(domain_wait_s=0.05)).run(
                request_id, ExtractRequest(url="https://example.com/a")
            )
    finally:
        busy.release()

    assert time.monotonic() - started < 5.0
    assert raised.value.code == "domain_wait"
    assert raised.value.status_code == 504
    events = read_trace_events(trace_db, request_id)
    assert [event for event, _ in events][-1] == "request.failed"
    assert "domain.timeout" in [event for event, _ in events]
    assert dict(events)["stage.timeout"]["error_code"] == "domain_wait"


def test_domain_wait_budget_is_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOMAIN_WAIT_S", "2.5")
    assert OrchestratorConfig.from_env().domain_wait_s == 2.5

    with pytest.raises(ValueError):
        OrchestratorConfig(domain_wait_s=0)


def test_pagination_respects_max_pages(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[int] = []

    def fake_search(
        query: str, *, pageno: int = 1, timeout_s: float = 0.0
    ) -> dict[str, object]:
        attempts.append(pageno)
        return {
            "results": [
                search_hit(f"https://example.com/{pageno}", f"Page {pageno}")
            ]
        }

    monkeypatch.setattr("app.orchestrator.fetch_search_response", fake_search)
    monkeypatch.setattr(
        "app.orchestrator.fetch_target_page",
        lambda url, *, total_timeout_s=None: page_snapshot(url),
    )

    response = Orchestrator(_config()).run(
        uuid4(), ExtractRequest(query="q", max_results=10, max_pages=2)
    )

    assert attempts == [1, 2]
    assert response.counts.selected == 2


def test_search_retries_exhausted_fails(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[int] = []

    def fake_search(
        query: str, *, pageno: int = 1, timeout_s: float = 0.0
    ) -> dict[str, object]:
        attempts.append(pageno)
        raise SearchError("temporary", retryable=True)

    monkeypatch.setattr("app.orchestrator.fetch_search_response", fake_search)

    request_id = uuid4()
    with pytest.raises(PipelineError) as raised:
        Orchestrator(_config(search_retries=1)).run(
            request_id, ExtractRequest(query="q", max_results=1, max_pages=1)
        )

    assert raised.value.code == "search_failed"
    assert attempts == [1, 1]
    event_types = [event for event, _ in read_trace_events(trace_db, request_id)]
    assert event_types.count("retry.scheduled") == 1
    assert event_types[-1] == "request.failed"


def test_queued_requests_all_resolve(trace_db: Path) -> None:
    request_queue = RequestQueue(
        cast(Orchestrator, _SlowOrchestrator(delay_s=0.2)),
        max_size=3,
        wait_s=2.0,
    )
    request_queue.start()
    request_ids = [uuid4(), uuid4(), uuid4()]
    results: list[ExtractResponse] = []
    lock = threading.Lock()

    def submit(request_id: UUID) -> None:
        response = request_queue.submit(
            request_id, ExtractRequest(url="https://example.com/a")
        )
        with lock:
            results.append(response)

    threads = [
        threading.Thread(target=submit, args=(request_id,))
        for request_id in request_ids
    ]
    for thread in threads:
        thread.start()
    try:
        for thread in threads:
            thread.join(timeout=3)
    finally:
        request_queue.stop()

    assert all(not thread.is_alive() for thread in threads)
    assert len(results) == 3
    assert {response.request_id for response in results} == {
        str(request_id) for request_id in request_ids
    }


def test_llm_filter_drops_irrelevant_hits(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hits = [
        search_hit("https://example.com/a", "A"),
        search_hit("https://example.com/b", "B"),
        search_hit("https://example.com/c", "C"),
    ]
    monkeypatch.setattr(
        "app.orchestrator.fetch_search_response",
        lambda query, *, pageno=1, timeout_s=0.0: {"results": hits},
    )
    fetch_calls: list[str] = []

    def fake_fetch(
        url: str, *, total_timeout_s: float | None = None
    ) -> FetchOutcome:
        fetch_calls.append(url)
        return page_snapshot(url)

    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)
    seen: dict[str, object] = {}

    def fake_filter(
        query: str, candidates: list[object], *, timeout_s: float = 0.0
    ) -> RelevanceSelection:
        seen["query"] = query
        seen["urls"] = [hit["url"] for hit in candidates if isinstance(hit, dict)]
        seen["timeout"] = timeout_s
        return RelevanceSelection(
            frozenset(
                {
                    "https://example.com/a",
                    "https://example.com/c",
                }
            )
        )

    monkeypatch.setattr("app.orchestrator.select_relevant_hits", fake_filter)

    request_id = uuid4()
    response = Orchestrator(_config(llm_filter_enabled=True)).run(
        request_id,
        ExtractRequest(query=" python ", max_results=3, max_pages=1),
    )

    timeout = seen.pop("timeout")
    assert isinstance(timeout, float) and 0 < timeout <= 10.0
    assert seen == {
        "query": "python",
        "urls": [
            "https://example.com/a",
            "https://example.com/b",
            "https://example.com/c",
        ],
    }
    assert fetch_calls == [
        "https://example.com/a",
        "https://example.com/c",
    ]
    assert response.outcome == "completed"
    assert response.counts.selected == 2
    events = read_trace_events(trace_db, request_id)
    assert [event for event, _ in events][:7] == [
        "request.started",
        "search.started",
        "search.completed",
        "normalization.started",
        "normalization.completed",
        "relevance.started",
        "relevance.completed",
    ]
    assert dict(events)["relevance.completed"] == {
        "candidate_count": 3,
        "kept_count": 2,
        "dropped_count": 1,
        "kept": ["https://example.com/a", "https://example.com/c"],
        "dropped": ["https://example.com/b"],
    }


def test_llm_filter_failure_keeps_everysearch_hit(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hits = [
        search_hit("https://example.com/a", "A"),
        search_hit("https://example.com/b", "B"),
    ]
    monkeypatch.setattr(
        "app.orchestrator.fetch_search_response",
        lambda query, *, pageno=1, timeout_s=0.0: {"results": hits},
    )
    fetch_calls: list[str] = []

    def fake_fetch(
        url: str, *, total_timeout_s: float | None = None
    ) -> FetchOutcome:
        fetch_calls.append(url)
        return page_snapshot(url)

    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)
    monkeypatch.setattr(
        "app.orchestrator.select_relevant_hits",
        lambda query, candidates, *, timeout_s=0.0: RelevanceFailure(
            "llm_request_failed"
        ),
    )

    request_id = uuid4()
    response = Orchestrator(_config(llm_filter_enabled=True)).run(
        request_id,
        ExtractRequest(query="q", max_results=2, max_pages=1),
    )

    assert fetch_calls == [
        "https://example.com/a",
        "https://example.com/b",
    ]
    assert response.counts.selected == 2
    events = read_trace_events(trace_db, request_id)
    assert [event for event, _ in events].count("relevance.failed") == 1
    assert dict(events)["relevance.failed"] == {
        "candidate_count": 2,
        "error_code": "llm_request_failed",
    }


def test_llm_filter_without_strict_schema_keeps_everysearch_hit(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hits = [
        search_hit("https://example.com/a", "A"),
        search_hit("https://example.com/b", "B"),
    ]
    monkeypatch.setattr(
        "app.orchestrator.fetch_search_response",
        lambda query, *, pageno=1, timeout_s=0.0: {"results": hits},
    )
    fetch_calls: list[str] = []

    def fake_fetch(
        url: str, *, total_timeout_s: float | None = None
    ) -> FetchOutcome:
        fetch_calls.append(url)
        return page_snapshot(url)

    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)
    monkeypatch.setattr(
        "app.orchestrator.select_relevant_hits",
        lambda query, candidates, *, timeout_s=0.0: RelevanceFailure(
            "llm_structured_output_unsupported"
        ),
    )

    request_id = uuid4()
    response = Orchestrator(_config(llm_filter_enabled=True)).run(
        request_id,
        ExtractRequest(query="q", max_results=2, max_pages=1),
    )

    assert fetch_calls == [
        "https://example.com/a",
        "https://example.com/b",
    ]
    assert response.counts.selected == 2
    events = read_trace_events(trace_db, request_id)
    assert dict(events)["relevance.failed"] == {
        "candidate_count": 2,
        "error_code": "llm_structured_output_unsupported",
    }


def test_llm_filter_is_skipped_when_disabled(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hits = [
        search_hit("https://example.com/a", "A"),
        search_hit("https://example.com/b", "B"),
    ]
    monkeypatch.setattr(
        "app.orchestrator.fetch_search_response",
        lambda query, *, pageno=1, timeout_s=0.0: {"results": hits},
    )
    monkeypatch.setattr(
        "app.orchestrator.fetch_target_page",
        lambda url, *, total_timeout_s=None: page_snapshot(url),
    )
    monkeypatch.setattr(
        "app.orchestrator.select_relevant_hits",
        lambda *args, **kwargs: pytest.fail("filter should not run"),
    )

    request_id = uuid4()
    Orchestrator(_config()).run(
        request_id,
        ExtractRequest(query="q", max_results=2, max_pages=1),
    )

    event_types = [
        event for event, _ in read_trace_events(trace_db, request_id)
    ]
    assert not [t for t in event_types if t.startswith("relevance.")]


def test_llm_filter_is_skipped_for_a_singlesearch_hit(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "app.orchestrator.fetch_search_response",
        lambda query, *, pageno=1, timeout_s=0.0: {
            "results": [search_hit("https://example.com/a", "A")]
        },
    )
    monkeypatch.setattr(
        "app.orchestrator.fetch_target_page",
        lambda url, *, total_timeout_s=None: page_snapshot(url),
    )
    monkeypatch.setattr(
        "app.orchestrator.select_relevant_hits",
        lambda *args, **kwargs: pytest.fail("filter should not run"),
    )

    request_id = uuid4()
    response = Orchestrator(_config(llm_filter_enabled=True)).run(
        request_id,
        ExtractRequest(query="q", max_results=1, max_pages=1),
    )

    assert response.counts.selected == 1
    event_types = [
        event for event, _ in read_trace_events(trace_db, request_id)
    ]
    assert not [t for t in event_types if t.startswith("relevance.")]


def test_low_value_hits_are_dropped_before_the_llm(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = [
        search_hit("https://example.com/login", "Login"),
        search_hit("https://example.com/posts/a", "A"),
        search_hit("https://facebook.com/share?u=x", "Share"),
        search_hit("https://example.com/posts/b", "B"),
    ]
    monkeypatch.setattr(
        "app.orchestrator.fetch_search_response",
        lambda query, *, pageno=1, timeout_s=0.0: {"results": results},
    )
    fetch_calls: list[str] = []

    def fake_fetch(
        url: str, *, total_timeout_s: float | None = None
    ) -> FetchOutcome:
        fetch_calls.append(url)
        return page_snapshot(url)

    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)
    candidates_seen: list[str] = []

    def fake_filter(
        query: str, candidates: list[object], *, timeout_s: float = 0.0
    ) -> RelevanceSelection:
        candidates_seen.extend(
            hit["url"] for hit in candidates if isinstance(hit, dict)
        )
        return RelevanceSelection(frozenset(candidates_seen))

    monkeypatch.setattr("app.orchestrator.select_relevant_hits", fake_filter)

    request_id = uuid4()
    response = Orchestrator(_config(llm_filter_enabled=True)).run(
        request_id,
        ExtractRequest(query="q", max_results=4, max_pages=1),
    )

    expected = ["https://example.com/posts/a", "https://example.com/posts/b"]
    assert candidates_seen == expected
    assert fetch_calls == expected
    assert response.counts.selected == 2
    normalized = dict(read_trace_events(trace_db, request_id))[
        "normalization.completed"
    ]
    assert normalized["low_value_count"] == 2
    assert normalized["selected_count"] == 2


def test_llm_filter_backfills_from_another_search_page(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pages = {
        1: [
            search_hit("https://example.com/a", "A"),
            search_hit("https://example.com/b", "B"),
            search_hit("https://example.com/c", "C"),
            search_hit("https://example.com/d", "D"),
        ],
        2: [search_hit("https://example.com/e", "E")],
    }
    search_calls: list[int] = []

    def fake_search(
        query: str, *, pageno: int = 1, timeout_s: float = 0.0
    ) -> dict[str, object]:
        search_calls.append(pageno)
        return {"results": pages.get(pageno, [])}

    monkeypatch.setattr("app.orchestrator.fetch_search_response", fake_search)
    fetch_calls: list[str] = []

    def fake_fetch(
        url: str, *, total_timeout_s: float | None = None
    ) -> FetchOutcome:
        fetch_calls.append(url)
        return page_snapshot(url)

    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)
    rounds: list[list[str]] = []

    def fake_filter(
        query: str, candidates: list[object], *, timeout_s: float = 0.0
    ) -> RelevanceSelection:
        urls = [hit["url"] for hit in candidates if isinstance(hit, dict)]
        rounds.append(urls)
        keep = urls[:1] if len(rounds) == 1 else urls[:2]
        return RelevanceSelection(frozenset(keep))

    monkeypatch.setattr("app.orchestrator.select_relevant_hits", fake_filter)

    request_id = uuid4()
    response = Orchestrator(_config(llm_filter_enabled=True)).run(
        request_id,
        ExtractRequest(query="q", max_results=2, max_pages=2),
    )

    assert search_calls == [1, 2]
    assert rounds == [
        [
            "https://example.com/a",
            "https://example.com/b",
        ],
        ["https://example.com/a", "https://example.com/e"],
    ]
    assert fetch_calls == ["https://example.com/a", "https://example.com/e"]
    assert response.counts.selected == 2
    events = read_trace_events(trace_db, request_id)
    assert [event for event, _ in events].count("relevance.completed") == 2
    backfill = [
        details for event, details in events if event == "relevance.backfill"
    ]
    assert backfill == [{"page": 2, "kept_count": 1, "wanted": 2}]


def test_only_max_results_pages_are_fetched(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hits = [
        search_hit("https://example.com/a", "A"),
        search_hit("https://example.com/b", "B"),
        search_hit("https://example.com/c", "C"),
        search_hit("https://example.com/d", "D"),
    ]
    monkeypatch.setattr(
        "app.orchestrator.fetch_search_response",
        lambda query, *, pageno=1, timeout_s=0.0: {"results": hits},
    )
    fetch_calls: list[str] = []

    def fake_fetch(
        url: str, *, total_timeout_s: float | None = None
    ) -> FetchOutcome:
        fetch_calls.append(url)
        return page_snapshot(url)

    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)
    rounds: list[list[str]] = []

    def fake_filter(
        query: str, candidates: list[object], *, timeout_s: float = 0.0
    ) -> RelevanceSelection:
        urls = [hit["url"] for hit in candidates if isinstance(hit, dict)]
        rounds.append(urls)
        return RelevanceSelection(frozenset(urls))

    monkeypatch.setattr("app.orchestrator.select_relevant_hits", fake_filter)

    response = Orchestrator(_config(llm_filter_enabled=True)).run(
        uuid4(),
        ExtractRequest(query="q", max_results=2, max_pages=1),
    )

    assert rounds == [[
        "https://example.com/a",
        "https://example.com/b",
    ]]
    assert fetch_calls == ["https://example.com/a", "https://example.com/b"]
    assert response.counts.selected == 2


def test_llm_filter_is_enabled_by_configured_attributes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.relevance.LLM_API_KEY", "test-key")
    assert OrchestratorConfig.from_env().llm_filter_enabled is True

    monkeypatch.setattr("app.relevance.LLM_API_KEY", "")
    assert OrchestratorConfig.from_env().llm_filter_enabled is False

    monkeypatch.setattr("app.relevance.LLM_API_KEY", "test-key")
    monkeypatch.setattr("app.relevance.LLM_MODEL", "")
    assert OrchestratorConfig.from_env().llm_filter_enabled is False


def _two_host_search(monkeypatch: pytest.MonkeyPatch) -> None:
    hits = [
        search_hit("https://a.example/one", "One"),
        search_hit("https://b.example/two", "Two"),
    ]
    monkeypatch.setattr(
        "app.orchestrator.fetch_search_response",
        lambda query, *, pageno=1, timeout_s=0.0: {"results": hits},
    )


def _tracked_fetch(
    delays: dict[str, float],
) -> tuple[Callable[..., FetchOutcome], dict[str, int]]:
    """A fetch that records peak concurrency and finishes per-URL on a delay."""
    lock = threading.Lock()
    state = {"active": 0, "maximum": 0}

    def fake_fetch(url: str, *, total_timeout_s: float | None = None) -> FetchOutcome:
        with lock:
            state["active"] += 1
            state["maximum"] = max(state["maximum"], state["active"])
        time.sleep(delays.get(url, 0.0))
        with lock:
            state["active"] -= 1
        return page_snapshot(url)

    return fake_fetch, state


def test_batch_fetches_different_hosts_concurrently(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _two_host_search(monkeypatch)
    fake_fetch, state = _tracked_fetch(
        {"https://a.example/one": 0.2, "https://b.example/two": 0.2}
    )
    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)

    response = Orchestrator(_config(fetch_parallelism=2)).run(
        uuid4(), ExtractRequest(query="q", max_results=2, max_pages=1)
    )

    assert response.counts.extracted == 2
    assert state["maximum"] == 2


def test_batch_serializes_a_shared_host(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hits = [
        search_hit("https://example.com/a", "A"),
        search_hit("https://example.com/b", "B"),
    ]
    monkeypatch.setattr(
        "app.orchestrator.fetch_search_response",
        lambda query, *, pageno=1, timeout_s=0.0: {"results": hits},
    )
    fake_fetch, state = _tracked_fetch(
        {"https://example.com/a": 0.1, "https://example.com/b": 0.1}
    )
    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)

    response = Orchestrator(_config(fetch_parallelism=2)).run(
        uuid4(), ExtractRequest(query="q", max_results=2, max_pages=1)
    )

    assert response.counts.extracted == 2
    assert state["maximum"] == 1


def test_batch_output_follows_hit_order_not_completion_order(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _two_host_search(monkeypatch)
    fake_fetch, _ = _tracked_fetch(
        {"https://a.example/one": 0.2, "https://b.example/two": 0.0}
    )
    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)

    response = Orchestrator(_config(fetch_parallelism=2)).run(
        uuid4(), ExtractRequest(query="q", max_results=2, max_pages=1)
    )

    assert [page.requested_url for page in response.pages] == [
        "https://a.example/one",
        "https://b.example/two",
    ]


def test_rank_runs_before_the_max_results_cap(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hits = [search_hit(f"https://h{index}.example/{index}", f"H{index}") for index in range(8)]
    hits[-1]["score"] = 9.0
    monkeypatch.setattr(
        "app.orchestrator.fetch_search_response",
        lambda query, *, pageno=1, timeout_s=0.0: {"results": hits},
    )
    fetch_calls: list[str] = []

    def fake_fetch(
        url: str, *, total_timeout_s: float | None = None
    ) -> FetchOutcome:
        fetch_calls.append(url)
        return page_snapshot(url)

    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)

    response = Orchestrator(_config()).run(
        uuid4(), ExtractRequest(query="q", max_results=5, max_pages=1)
    )

    assert len(fetch_calls) == 5
    assert fetch_calls[0] == "https://h7.example/7"
    assert response.counts.selected == 5


def test_batch_is_capped_at_max_results(
    trace_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _two_host_search(monkeypatch)
    monkeypatch.setattr(
        "app.orchestrator.fetch_target_page",
        lambda url, *, total_timeout_s=None: page_snapshot(url),
    )

    response = Orchestrator(_config()).run(
        uuid4(), ExtractRequest(query="q", max_results=1, max_pages=1)
    )

    assert [page.requested_url for page in response.pages] == ["https://a.example/one"]
