import logging
import queue
import random
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from queue import Empty, Full
from typing import TypeVar
from urllib.parse import urlsplit
from uuid import UUID

from app.cleaner import clean_to_markdown
from app.deadlines import DeadlineController, DeadlineExceeded
from app.defaults import REQUEST_TIMEOUT_S
from app.domain_map import domain_map
from app.fetcher import fetch_target_page
from app.httpfetch import extract_http_text
from app.media import transcribe_media
from app.pipeline import (
    Action,
    CleanPage,
    ExecutableAction,
    ExtractedPage,
    ExtractRequest,
    ExtractResponse,
    Fail,
    FetchBatch,
    FetchPage,
    FetchTarget,
    FilterHits,
    Finish,
    HttpText,
    OrchestratorConfig,
    Pause,
    PipelineError,
    PipelineState,
    SearchPage,
    TranscribeMedia,
    Transition,
    action_started_event,
    batch_finished,
    build_response,
    clean_finished,
    failed_page,
    fetch_finished,
    http_finished,
    media_finished,
    next_page_action,
    relevance_finished,
    search_failed,
    search_succeeded,
    start_pipeline,
)
from app.relevance import select_relevant_hits
from app.search import SearchError, fetch_search_response
from app.timing import elapsed_ms
from app.tracer import (
    TraceError,
    TraceEvent,
    request_event,
    stage_event,
    trace_event,
    write_events,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")


class QueueFullError(RuntimeError):
    pass


class QueueExpiredError(RuntimeError):
    pass


class RequestDeadlineError(RuntimeError):
    pass


class QueueStoppedError(RuntimeError):
    pass


def _start_events(
    state: PipelineState, action: ExecutableAction
) -> tuple[TraceEvent, ...]:
    """A batch traces each page's first stage up front, in ordinal order."""
    if isinstance(action, FetchBatch):
        return tuple(
            action_started_event(state, next_page_action(state, target.url, target.ordinal))
            for target in action.targets
        )
    return (action_started_event(state, action),)


def _timeout_message(code: str) -> str:
    if code == "domain_wait":
        return "The site stayed busy past the domain wait budget."
    return "The request exceeded its time budget."


_SECRET_PARAM = re.compile(r"(?i)\b(api[_-]?key|token|password|secret)=\S+")
MAX_RECEIPT_CHARS = 240


def _receipt(extract_request: ExtractRequest) -> tuple[str, str]:
    """Mode plus a bounded, redacted input summary for queue traces."""
    query_text = (extract_request.query or "").strip()
    url_text = (extract_request.url or "").strip()
    if query_text or not url_text:
        redacted_query = _SECRET_PARAM.sub(r"\1=[redacted]", query_text)
        return "query", " ".join(redacted_query.split())[:MAX_RECEIPT_CHARS]
    parsed_url = urlsplit(url_text)
    hostname = parsed_url.hostname or ""
    if ":" in hostname:
        hostname = f"[{hostname}]"
    try:
        port_suffix = f":{parsed_url.port}" if parsed_url.port else ""
    except ValueError:
        port_suffix = ""
    summary = f"{parsed_url.scheme}://{hostname}{port_suffix}{parsed_url.path}"
    return "url", summary[:MAX_RECEIPT_CHARS]


@dataclass(frozen=True, slots=True)
class PageResult:
    """One page's outcome and trace events, owned by the batch parent."""

    ordinal: int
    page: ExtractedPage
    events: tuple[TraceEvent, ...]


@dataclass(slots=True)
class _Job:
    request_id: UUID
    request: ExtractRequest
    enqueued_at: float
    deadlines: DeadlineController
    future: Future[ExtractResponse]
    started_event: threading.Event
    cancelled_event: threading.Event


class Orchestrator:
    def __init__(self, config: OrchestratorConfig | None = None) -> None:
        self._config = config or OrchestratorConfig()

    def run(
        self,
        request_id: UUID,
        request: ExtractRequest,
        deadlines: DeadlineController | None = None,
    ) -> ExtractResponse:
        deadlines = deadlines or DeadlineController(
            request_id, time.monotonic() + self._config.request_timeout_s
        )
        started_at = time.monotonic()
        step = start_pipeline(request_id, request, self._config)
        write_events(request_id, step.events)
        pipeline_state, current_action = step.state, step.action

        while True:
            if isinstance(current_action, Finish):
                return self._report_success(request_id, pipeline_state, started_at)

            if isinstance(current_action, Fail):
                raise self._report_failure(request_id, current_action.error, started_at)

            if isinstance(current_action, Pause):
                try:
                    deadlines.sleep(self._pause_delay(current_action))
                except DeadlineExceeded:
                    current_action = Fail(
                        PipelineError(
                            "request_timeout",
                            _timeout_message("request_timeout"),
                            504,
                        )
                    )
                    continue
                current_action = current_action.next_action
                continue

            write_events(request_id, _start_events(pipeline_state, current_action))
            try:
                step = self._execute(pipeline_state, current_action, deadlines)
            except DeadlineExceeded as exc:
                step = Transition(
                    pipeline_state,
                    Fail(
                        PipelineError(
                            exc.code,
                            _timeout_message(exc.code),
                            504,
                        )
                    ),
                )
            write_events(request_id, step.events)
            pipeline_state, current_action = step.state, step.action

    def _report_success(
        self, request_id: UUID, state: PipelineState, started_at: float
    ) -> ExtractResponse:
        extract_response = build_response(state)
        duration_ms = elapsed_ms(started_at)
        counts = extract_response.counts
        write_events(
            request_id,
            (
                request_event(
                    extract_response.outcome,
                    outcome=extract_response.outcome,
                    counts=counts.model_dump(),
                    elapsed_ms=duration_ms,
                ),
            ),
        )
        logger.info(
            "request finished request_id=%s outcome=%s pages=%d"
            " extracted=%d failed=%d elapsed_ms=%d",
            request_id,
            extract_response.outcome,
            counts.selected,
            counts.extracted,
            counts.failed,
            duration_ms,
        )
        return extract_response

    def _report_failure(
        self, request_id: UUID, error: PipelineError, started_at: float
    ) -> PipelineError:
        duration_ms = elapsed_ms(started_at)
        write_events(
            request_id,
            (
                request_event(
                    "failed", error_code=error.code, elapsed_ms=duration_ms
                ),
            ),
        )
        logger.warning(
            "request failed request_id=%s error=%s elapsed_ms=%d",
            request_id,
            error.code,
            duration_ms,
        )
        return error

    def _execute(
        self,
        state: PipelineState,
        action: ExecutableAction,
        deadlines: DeadlineController,
    ) -> Transition:
        if isinstance(action, FetchBatch):
            return self._execute_batch(state, action, deadlines)

        if isinstance(action, SearchPage):
            def search(stage_timeout_s: float) -> Transition:
                try:
                    search_response = fetch_search_response(
                        state.query_text, pageno=action.page, timeout_s=stage_timeout_s
                    )
                except SearchError as exc:
                    return search_failed(state, action, exc, self._config)
                return search_succeeded(state, action, search_response, self._config)

            return deadlines.run_stage("search", self._config.search_timeout_s, search)

        if isinstance(action, FetchPage):
            fetch_outcome = self._on_domain(
                deadlines,
                action.url,
                "fetch",
                self._config.fetch_timeout_s,
                lambda stage_timeout_s: fetch_target_page(
                    action.url, total_timeout_s=stage_timeout_s
                ),
            )
            return fetch_finished(state, action, fetch_outcome, self._config)

        if isinstance(action, HttpText):
            http_result = self._on_domain(
                deadlines,
                action.url,
                "http",
                self._config.http_timeout_s,
                lambda stage_timeout_s: extract_http_text(
                    action.url, timeout_s=stage_timeout_s
                ),
            )
            return http_finished(state, action, http_result)

        if isinstance(action, TranscribeMedia):
            media_result = self._on_domain(
                deadlines,
                action.url,
                "media",
                self._config.media_timeout_s,
                lambda stage_timeout_s: transcribe_media(
                    action.url,
                    max_duration_s=self._config.media_duration_max_s,
                    timeout_s=stage_timeout_s,
                    language_hint=self._config.stt_language or None,
                    deadlines=deadlines.child(stage_timeout_s),
                ),
            )
            return media_finished(state, action, media_result)

        if isinstance(action, CleanPage):
            clean_outcome = deadlines.run_stage(
                "clean",
                deadlines.remaining(),
                lambda _: clean_to_markdown(
                    action.snapshot.raw_page_html, action.snapshot.final_url
                ),
            )
            return clean_finished(state, action, clean_outcome)

        if isinstance(action, FilterHits):
            relevance_outcome = deadlines.run_stage(
                "relevance",
                self._config.llm_filter_timeout_s,
                lambda stage_timeout_s: select_relevant_hits(
                    state.query_text, state.hits, timeout_s=stage_timeout_s
                ),
            )
            return relevance_finished(state, relevance_outcome)

        raise TypeError(f"unsupported action: {type(action).__name__}")

    def _execute_batch(
        self,
        state: PipelineState,
        batch: FetchBatch,
        deadlines: DeadlineController,
    ) -> Transition:
        """Fetch every target concurrently, then fold the pages back in order."""
        pool = ThreadPoolExecutor(
            max_workers=min(self._config.fetch_parallelism, len(batch.targets)),
            thread_name_prefix="fetch",
        )
        try:
            futures = [
                pool.submit(
                    self._run_page,
                    state,
                    target,
                    next_page_action(state, target.url, target.ordinal),
                    deadlines,
                )
                for target in batch.targets
            ]
            results = [
                self._collect_page(target, future, deadlines)
                for target, future in zip(batch.targets, futures)
            ]
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        results.sort(key=lambda result: result.ordinal)
        return batch_finished(
            state,
            [result.page for result in results],
            tuple(event for result in results for event in result.events),
        )

    @staticmethod
    def _collect_page(
        target: FetchTarget, future: Future[PageResult], deadlines: DeadlineController
    ) -> PageResult:
        """One page's failure must not discard its already-finished siblings."""
        try:
            return deadlines.wait_for(future)
        except (DeadlineExceeded, TraceError):
            raise
        except Exception:
            logger.exception(
                "page task failed ordinal=%d url=%s", target.ordinal, target.url
            )
            return PageResult(
                target.ordinal,
                failed_page(
                    target.url, "internal_error", "The page failed unexpectedly."
                ),
                (
                    stage_event(
                        "fetch",
                        "failed",
                        ordinal=target.ordinal,
                        url=target.url,
                        error_code="internal_error",
                    ),
                ),
            )

    def _run_page(
        self,
        state: PipelineState,
        target: FetchTarget,
        first_action: ExecutableAction,
        deadline: DeadlineController,
    ) -> PageResult:
        """Read one page end to end, touching only config, deadlines and domain_map."""
        deadline.sleep(self._page_delay())
        page_state = replace(state, pages=())
        action: Action = first_action
        events: list[TraceEvent] = []
        while not isinstance(action, (Finish, Fail)):
            if isinstance(action, Pause):
                deadline.sleep(self._pause_delay(action))
                action = action.next_action
                events.append(action_started_event(page_state, action))
                continue
            step = self._execute(page_state, action, deadline)
            events.extend(step.events)
            page_state, action = step.state, step.action
            if not isinstance(action, (Finish, Fail, Pause)):
                events.append(action_started_event(page_state, action))
        if isinstance(action, Fail):
            page = failed_page(target.url, action.error.code, action.error.message)
        else:
            page = page_state.pages[0]
        return PageResult(target.ordinal, page, tuple(events))

    def _on_domain(
        self,
        deadlines: DeadlineController,
        requested_url: str,
        stage_name: str,
        stage_limit_s: float,
        stage_operation: Callable[[float], T],
    ) -> T:
        """Run one network stage while holding its host's permit."""
        domain_key, domain_lock = domain_map.lock_for(requested_url)
        with deadlines.domain_permit(
            domain_key, domain_lock, wait_s=self._config.domain_wait_s
        ):
            return deadlines.run_stage(stage_name, stage_limit_s, stage_operation)

    def _pause_delay(self, pause_action: Pause) -> float:
        if pause_action.kind == "retry":
            return self._config.retry_backoff_s * pause_action.attempt
        return self._page_delay()

    def _page_delay(self) -> float:
        if self._config.page_delay_max_s <= 0:
            return 0.0
        return random.uniform(
            self._config.page_delay_min_s, self._config.page_delay_max_s
        )


class RequestQueue:
    """Bounded FIFO request queue draining through one worker thread.

    One request at a time; ``submit`` blocks until the worker starts the job, so
    the HTTP layer never waits longer than ``wait_s``.
    """

    def __init__(
        self,
        orchestrator: Orchestrator,
        *,
        max_size: int,
        wait_s: float,
        request_timeout_s: float = REQUEST_TIMEOUT_S,
        on_worker_stop: Callable[[], None] | None = None,
    ) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        if wait_s <= 0 or request_timeout_s <= 0:
            raise ValueError("wait_s and request_timeout_s must be positive")
        self._orchestrator = orchestrator
        self._wait_s = wait_s
        self._request_timeout_s = request_timeout_s
        self._queue: queue.Queue[_Job | None] = queue.Queue(maxsize=max_size)
        self._stopping = threading.Event()
        self._on_worker_stop = on_worker_stop
        self._thread = threading.Thread(
            target=self._work, name="pipeline-worker", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stopping.set()
        self._fail_pending()
        try:
            self._queue.put_nowait(None)
        except Full:
            pass
        self._thread.join(timeout=10)
        if self._thread.is_alive():
            logger.warning("request worker did not stop within 10s")
        self._fail_pending()

    def _fail_pending(self) -> None:
        """Reject jobs that never started, so shutdown is prompt and traced."""
        while True:
            try:
                pending_job = self._queue.get_nowait()
            except Empty:
                return
            if pending_job is None or pending_job.future.done():
                continue
            pending_job.started_event.set()
            try:
                self._record_queue_event(
                    pending_job.request_id,
                    "request.cancelled",
                    pending_job.request,
                    reason="shutdown",
                    queue_wait_ms=elapsed_ms(pending_job.enqueued_at),
                )
            except Exception:
                logger.warning("trace write failed while stopping queued request")
            pending_job.future.set_exception(QueueStoppedError("queue stopped"))

    def submit(self, request_id: UUID, request: ExtractRequest) -> ExtractResponse:
        enqueued_at = time.monotonic()
        queued_job = _Job(
            request_id=request_id,
            request=request,
            enqueued_at=enqueued_at,
            deadlines=DeadlineController(
                request_id, enqueued_at + self._request_timeout_s
            ),
            future=Future(),
            started_event=threading.Event(),
            cancelled_event=threading.Event(),
        )
        self._record_queue_event(
            request_id, "request.received", request, queue_depth=self._queue.qsize()
        )
        try:
            self._queue.put_nowait(queued_job)
        except Full as exc:
            self._record_queue_event(
                request_id, "request.queue_rejected", request, reason="queue_full"
            )
            raise QueueFullError("request queue is full") from exc
        if not queued_job.started_event.wait(timeout=self._wait_s):
            self._cancel_job(
                queued_job, "queue_expired", queue_wait_ms=elapsed_ms(enqueued_at)
            )
            raise QueueExpiredError("request timed out while queued")
        try:
            return queued_job.deadlines.wait_for(queued_job.future)
        except DeadlineExceeded as exc:
            if queued_job.future.done():
                raise
            self._cancel_job(
                queued_job, "request_deadline", elapsed_ms=elapsed_ms(enqueued_at)
            )
            raise RequestDeadlineError("request deadline expired") from exc

    def _cancel_job(self, queued_job: _Job, reason: str, **details: object) -> None:
        queued_job.cancelled_event.set()
        queued_job.future.cancel()
        self._record_queue_event(
            queued_job.request_id,
            "request.cancelled",
            queued_job.request,
            reason=reason,
            **details,
        )

    @staticmethod
    def _record_queue_event(
        request_id: UUID,
        event_type: str,
        request: ExtractRequest,
        **details: object,
    ) -> None:
        mode, input_summary = _receipt(request)
        write_events(
            request_id,
            (trace_event(event_type, mode=mode, input=input_summary, **details),),
        )

    def _work(self) -> None:
        try:
            while True:
                queued_job = self._next_job()
                if queued_job is None:
                    return
                if self._expire(queued_job):
                    continue
                queued_job.started_event.set()
                try:
                    write_events(
                        queued_job.request_id,
                        (
                            trace_event(
                                "request.dequeued",
                                queue_wait_ms=elapsed_ms(queued_job.enqueued_at),
                                worker=threading.current_thread().name,
                            ),
                        ),
                    )
                    extract_response = self._orchestrator.run(
                        queued_job.request_id,
                        queued_job.request,
                        deadlines=queued_job.deadlines,
                    )
                except Exception as exc:
                    if not queued_job.future.done():
                        queued_job.future.set_exception(exc)
                    else:
                        # Nobody is waiting any more: the request already expired.
                        logger.info(
                            "dropped late failure request_id=%s error=%s",
                            queued_job.request_id,
                            type(exc).__name__,
                        )
                else:
                    if not queued_job.future.done():
                        queued_job.future.set_result(extract_response)
        finally:
            if self._on_worker_stop is not None:
                try:
                    self._on_worker_stop()
                except Exception:
                    logger.exception("worker shutdown callback failed")

    def _next_job(self) -> _Job | None:
        while True:
            try:
                queued_job = self._queue.get(timeout=0.2)
            except Empty:
                if self._stopping.is_set():
                    return None
                continue
            if queued_job is None:
                return None
            return queued_job

    def _expire(self, queued_job: _Job) -> bool:
        if not queued_job.cancelled_event.is_set() and queued_job.deadlines.remaining() > 0:
            return False
        queued_job.started_event.set()
        if not queued_job.future.done():
            queued_job.future.set_exception(QueueExpiredError("queue wait expired"))
        return True

