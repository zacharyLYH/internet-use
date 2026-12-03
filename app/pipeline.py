import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app import stt
from app.cleaner import CleanFailure, CleanOutcome
from app.fetcher import FetchOutcome, PageSnapshot, RenderState, WarningCode
from app.httpfetch import HttpFailure, HttpOutcome, HttpSuccess
from app.linkfilter import is_low_value_url
from app.media import (
    MediaFailure,
    MediaOutcome,
    TranscriptSource,
    TranscriptState,
    is_media_url,
    is_transcribable_url,
)
from app.parser import SearchHit, parse_search_response
from app.relevance import (
    RelevanceFailure,
    RelevanceOutcome,
    is_configured,
)
from app.search import SearchError
from app.tracer import TraceEvent, request_event, stage_event, trace_event
from app.urls import is_valid_http_url

ExtractionState = Literal["extracted", "empty", "failed"]
RequestOutcome = Literal["completed", "completed_with_errors"]
Mode = Literal["query", "url"]
PauseKind = Literal["page", "retry"]

RETRYABLE_FETCH = frozenset({"network_error", "navigation_timeout"})

# Below this, a page is treated as a caption rather than the content, so a
# media-capable host still gets a transcription attempt.
THIN_TEXT_CHARS = 600


@dataclass(frozen=True, slots=True)
class OrchestratorConfig:
    search_timeout_s: float = 10.0
    fetch_timeout_s: float = 30.0
    search_retries: int = 2
    fetch_retries: int = 1
    retry_backoff_s: float = 0.25
    page_delay_min_s: float = 0.5
    page_delay_max_s: float = 1.0
    llm_filter_enabled: bool = False
    llm_filter_timeout_s: float = 10.0
    stt_enabled: bool = False
    stt_timeout_s: float = 300.0
    stt_language: str = ""
    media_timeout_s: float = 120.0
    media_duration_max_s: int = 1200
    http_timeout_s: float = 10.0
    http_text_enabled: bool = True

    def __post_init__(self) -> None:
        positive = {
            "search_timeout_s": self.search_timeout_s,
            "fetch_timeout_s": self.fetch_timeout_s,
            "llm_filter_timeout_s": self.llm_filter_timeout_s,
            "stt_timeout_s": self.stt_timeout_s,
            "media_timeout_s": self.media_timeout_s,
            "http_timeout_s": self.http_timeout_s,
        }
        non_negative = {
            "search_retries": self.search_retries,
            "fetch_retries": self.fetch_retries,
            "retry_backoff_s": self.retry_backoff_s,
            "page_delay_min_s": self.page_delay_min_s,
            "page_delay_max_s": self.page_delay_max_s,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be > 0")
        for name, value in non_negative.items():
            if value < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.media_duration_max_s < 1:
            raise ValueError("media_duration_max_s must be >= 1")
        if self.page_delay_min_s > self.page_delay_max_s:
            raise ValueError("page_delay_min_s must be <= page_delay_max_s")

    @classmethod
    def from_env(cls) -> Self:
        return cls(
            search_timeout_s=float(os.getenv("SEARCH_TIMEOUT_S", "10")),
            fetch_timeout_s=float(os.getenv("FETCH_TIMEOUT_S", "30")),
            search_retries=int(os.getenv("SEARCH_RETRIES", "2")),
            fetch_retries=int(os.getenv("FETCH_RETRIES", "1")),
            retry_backoff_s=float(os.getenv("RETRY_BACKOFF_S", "0.25")),
            page_delay_min_s=float(os.getenv("PAGE_DELAY_MIN_S", "0.5")),
            page_delay_max_s=float(os.getenv("PAGE_DELAY_MAX_S", "1.0")),
            llm_filter_enabled=is_configured(),
            llm_filter_timeout_s=float(os.getenv("LLM_FILTER_TIMEOUT_S", "10")),
            stt_enabled=stt.is_configured(),
            stt_timeout_s=float(os.getenv("STT_TIMEOUT_S", "300")),
            stt_language=stt.language() or "",
            media_timeout_s=float(os.getenv("MEDIA_TIMEOUT_S", "120")),
            media_duration_max_s=int(os.getenv("MAX_MEDIA_DURATION_S", "1200")),
            http_timeout_s=float(os.getenv("HTTP_TIMEOUT_S", "10")),
            http_text_enabled=os.getenv("HTTP_TEXT_ENABLED", "1") != "0",
        )


class ExtractRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str | None = None
    url: str | None = None
    max_results: int = Field(default=5, ge=1, le=20)
    max_pages: int = Field(default=3, ge=1, le=10)


class PageError(BaseModel):
    code: str
    message: str


class MediaDetails(BaseModel):
    platform: str | None = None
    duration_s: int | None = None
    transcript_source: TranscriptSource = "none"
    transcript_state: TranscriptState = "unavailable"
    transcript_chars: int = 0
    error_code: str | None = None
    error_message: str | None = None


class ExtractedPage(BaseModel):
    requested_url: str
    final_url: str | None = None
    title: str | None = None
    status_code: int | None = None
    content_type: str | None = None
    render_state: RenderState | None = None
    warnings: list[WarningCode] = Field(default_factory=list)
    extraction_state: ExtractionState
    markdown: str = ""
    media: MediaDetails | None = None
    error: PageError | None = None


class Counts(BaseModel):
    selected: int = 0
    fetched: int = 0
    extracted: int = 0
    empty: int = 0
    failed: int = 0
    transcribed: int = 0


class ExtractResponse(BaseModel):
    request_id: str
    outcome: RequestOutcome
    pages: list[ExtractedPage] = Field(default_factory=list)
    counts: Counts = Field(default_factory=Counts)


class PipelineError(RuntimeError):
    def __init__(self, code: str, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class PipelineState:
    request_id: UUID
    request: ExtractRequest
    mode: Mode
    hits: tuple[SearchHit, ...] = ()
    seen_urls: frozenset[str] = frozenset()
    pages: tuple[ExtractedPage, ...] = ()
    next_hit: int = 0
    searched_pages: int = 0
    media_enabled: bool = False
    http_text_enabled: bool = False

    @property
    def query_text(self) -> str:
        return (self.request.query or "").strip()


@dataclass(frozen=True, slots=True)
class SearchPage:
    page: int
    attempt: int


@dataclass(frozen=True, slots=True)
class FetchPage:
    url: str
    ordinal: int
    attempt: int


@dataclass(frozen=True, slots=True)
class CleanPage:
    snapshot: PageSnapshot
    ordinal: int


@dataclass(frozen=True, slots=True)
class TranscribeMedia:
    url: str
    ordinal: int
    text_page: ExtractedPage | None = None


@dataclass(frozen=True, slots=True)
class HttpText:
    url: str
    ordinal: int


@dataclass(frozen=True, slots=True)
class FilterHits:
    pass


@dataclass(frozen=True, slots=True)
class Pause:
    next_action: SearchPage | FetchPage
    kind: PauseKind
    attempt: int = 0


@dataclass(frozen=True, slots=True)
class Finish:
    pass


@dataclass(frozen=True, slots=True)
class Fail:
    error: PipelineError


ExecutableAction = (
    SearchPage | FetchPage | CleanPage | FilterHits | TranscribeMedia | HttpText
)
Action = ExecutableAction | Pause | Finish | Fail


@dataclass(frozen=True, slots=True)
class Transition:
    state: PipelineState
    action: Action
    events: tuple[TraceEvent, ...] = ()


def start_pipeline(
    request_id: UUID,
    request: ExtractRequest,
    config: OrchestratorConfig | None = None,
) -> Transition:
    query = (request.query or "").strip()
    url = (request.url or "").strip()
    if bool(query) == bool(url):
        raise PipelineError(
            "invalid_request",
            "Exactly one of query or url is required.",
            400,
        )

    mode: Mode = "query" if query else "url"
    details: dict[str, object] = {"mode": mode}
    if mode == "query":
        details["query"] = query[:500]
        details["max_results"] = request.max_results
        details["max_pages"] = request.max_pages
    else:
        details["url"] = url[:2000]
    events = (request_event("started", **details),)
    media_enabled = config is not None and config.stt_enabled
    http_text_enabled = config is not None and config.http_text_enabled
    state = PipelineState(
        request_id=request_id,
        request=request,
        mode=mode,
        media_enabled=media_enabled,
        http_text_enabled=http_text_enabled,
    )

    if mode == "query":
        return Transition(state, SearchPage(page=1, attempt=1), events)
    if not is_valid_http_url(url):
        error = PipelineError(
            "invalid_request",
            "url must be an absolute http(s) URL without credentials.",
            400,
        )
        return Transition(state, Fail(error), events)
    return Transition(state, _next_action(state, url, 1), events)


def search_succeeded(
    state: PipelineState,
    action: SearchPage,
    response: Mapping[str, Any],
    config: OrchestratorConfig,
) -> Transition:
    results = response.get("results")
    result_count = len(results) if isinstance(results, list) else 0
    events = [
        stage_event(
            "search",
            "completed",
            page=action.page,
            attempt=action.attempt,
            result_count=result_count,
        ),
        stage_event(
            "normalization",
            "started",
            page=action.page,
            result_count=result_count,
        ),
    ]

    try:
        parsed_hits = parse_search_response(response)
    except ValueError:
        events.append(
            stage_event(
                "normalization",
                "failed",
                page=action.page,
                error_code="normalization_failed",
            )
        )
        error = PipelineError(
            "normalization_failed", "Search response could not be normalized."
        )
        return Transition(state, Fail(error), tuple(events))

    usable = [hit for hit in parsed_hits if not is_low_value_url(hit["url"])]
    hits, new_hits = _merge_hits(state, usable)
    events.append(
        stage_event(
            "normalization",
            "completed",
            page=action.page,
            selected_count=len(new_hits),
            low_value_count=len(parsed_hits) - len(usable),
            selected=_hit_details(new_hits),
        )
    )
    next_state = replace(
        state,
        hits=tuple(hits),
        seen_urls=state.seen_urls | {hit["url"] for hit in new_hits},
        searched_pages=action.page,
    )
    return Transition(
        next_state,
        _next_after_search(next_state, action, new_hits, config),
        tuple(events),
    )


def _merge_hits(
    state: PipelineState, candidates: Sequence[SearchHit]
) -> tuple[list[SearchHit], list[SearchHit]]:
    """Append unseen candidates up to max_results; return (all hits, new hits)."""
    limit = state.request.max_results
    hits = list(state.hits)
    seen = set(state.seen_urls)
    new_hits: list[SearchHit] = []
    for hit in candidates:
        if len(hits) >= limit:
            break
        if hit["url"] in seen:
            continue
        seen.add(hit["url"])
        hits.append(hit)
        new_hits.append(hit)
    return hits, new_hits


def _next_after_search(
    state: PipelineState,
    action: SearchPage,
    new_hits: Sequence[SearchHit],
    config: OrchestratorConfig,
) -> Action:
    """Page again for more results, filter what we have, or start fetching."""
    if not new_hits:
        return _next_fetch(state)
    if (
        len(state.hits) < state.request.max_results
        and action.page < state.request.max_pages
    ):
        return Pause(SearchPage(page=action.page + 1, attempt=1), kind="page")
    if config.llm_filter_enabled and len(state.hits) > 1:
        return FilterHits()
    return _next_fetch(state)


def search_failed(
    state: PipelineState,
    action: SearchPage,
    error: SearchError,
    config: OrchestratorConfig,
) -> Transition:
    events = [
        stage_event(
            "search",
            "failed",
            page=action.page,
            attempt=action.attempt,
            error_code="search_failed",
            retryable=error.retryable,
        )
    ]
    if error.retryable and action.attempt < config.search_retries + 1:
        retry = trace_event(
            "retry.scheduled",
            stage="search",
            page=action.page,
            attempt=action.attempt + 1,
        )
        events.append(retry)
        next_search = SearchPage(page=action.page, attempt=action.attempt + 1)
        pause = Pause(next_search, kind="retry", attempt=action.attempt)
        return Transition(state, pause, tuple(events))
    failure = PipelineError("search_failed", "Search request failed.")
    return Transition(state, Fail(failure), tuple(events))


def fetch_finished(
    state: PipelineState,
    action: FetchPage,
    outcome: FetchOutcome,
    config: OrchestratorConfig,
) -> Transition:
    if isinstance(outcome, PageSnapshot):
        phase = "completed"
    else:
        phase = "failed"
    details = _fetch_details(outcome, action.ordinal, action.attempt)
    events = [stage_event("fetch", phase, **details)]

    if isinstance(outcome, PageSnapshot):
        return Transition(
            state, CleanPage(outcome, action.ordinal), tuple(events)
        )

    retryable = outcome.error_code in RETRYABLE_FETCH
    if retryable and action.attempt < config.fetch_retries + 1:
        retry = trace_event(
            "retry.scheduled",
            stage="fetch",
            ordinal=action.ordinal,
            attempt=action.attempt + 1,
        )
        events.append(retry)
        next_fetch = FetchPage(action.url, action.ordinal, action.attempt + 1)
        pause = Pause(next_fetch, kind="retry", attempt=action.attempt)
        return Transition(state, pause, tuple(events))

    page = ExtractedPage(
        requested_url=outcome.requested_url,
        warnings=list(outcome.warnings),
        extraction_state="failed",
        error=PageError(code=outcome.error_code, message=outcome.message),
    )
    return _finish_page(state, page, tuple(events))


def clean_finished(
    state: PipelineState, action: CleanPage, outcome: CleanOutcome
) -> Transition:
    snapshot = action.snapshot
    if isinstance(outcome, CleanFailure):
        event = stage_event(
            "extraction",
            "failed",
            ordinal=action.ordinal,
            url=snapshot.final_url,
            error_code=outcome.error_code,
        )
        page = _page_from_snapshot(
            snapshot,
            extraction_state="failed",
            error=PageError(code=outcome.error_code, message=outcome.message),
        )
    else:
        event = stage_event(
            "extraction",
            "completed",
            ordinal=action.ordinal,
            url=snapshot.final_url,
            extraction_state=outcome.extraction_state,
            source_html_bytes=outcome.source_html_bytes,
            markdown_bytes=outcome.markdown_bytes,
        )
        page = _page_from_snapshot(
            snapshot,
            extraction_state=outcome.extraction_state,
            markdown=outcome.markdown_content,
        )

    return _finish_page(state, page, (event,))


def _page_from_snapshot(
    snapshot: PageSnapshot,
    *,
    extraction_state: ExtractionState,
    markdown: str = "",
    error: PageError | None = None,
) -> ExtractedPage:
    return ExtractedPage(
        requested_url=snapshot.requested_url,
        final_url=snapshot.final_url,
        title=snapshot.title,
        status_code=snapshot.status_code,
        content_type=snapshot.content_type,
        render_state=snapshot.render_state,
        warnings=list(snapshot.warnings),
        extraction_state=extraction_state,
        markdown=markdown,
        error=error,
    )


def media_finished(
    state: PipelineState, action: TranscribeMedia, outcome: MediaOutcome
) -> Transition:
    if isinstance(outcome, MediaFailure):
        return _media_failed(state, action, outcome)

    metadata = outcome.metadata
    markdown = _media_markdown(
        metadata.title,
        metadata.description,
        metadata.uploader,
        metadata.duration_s,
        metadata.platform,
        outcome.transcript,
    )
    event = stage_event(
        "media",
        "completed",
        ordinal=action.ordinal,
        url=metadata.final_url,
        duration_s=metadata.duration_s,
        transcript_source=outcome.transcript_source,
        transcript_state=outcome.transcript_state,
        transcript_chars=len(outcome.transcript),
        error_code=outcome.error_code,
        error_message=outcome.error_message,
    )
    page = ExtractedPage(
        requested_url=metadata.requested_url,
        final_url=metadata.final_url,
        title=metadata.title or None,
        extraction_state="extracted" if markdown else "empty",
        markdown=markdown,
        media=MediaDetails(
            platform=metadata.platform,
            duration_s=metadata.duration_s,
            transcript_source=outcome.transcript_source,
            transcript_state=outcome.transcript_state,
            transcript_chars=len(outcome.transcript),
            error_code=outcome.error_code,
            error_message=outcome.error_message,
        ),
    )
    return _finish_page(state, page, (event,))


def _media_failed(
    state: PipelineState, action: TranscribeMedia, outcome: MediaFailure
) -> Transition:
    """Keep earlier prose, try the browser for text hosts, else fail the page."""
    event = stage_event(
        "media",
        "failed",
        ordinal=action.ordinal,
        url=action.url,
        error_code=outcome.error_code,
        error_message=outcome.error_message,
    )
    if action.text_page is not None:
        return _finish_page(state, action.text_page, (event,))
    if is_transcribable_url(action.url) and not is_media_url(action.url):
        # A text-first host: the browser may still render something.
        return Transition(state, _browse(action.url, action.ordinal), (event,))
    page = ExtractedPage(
        requested_url=outcome.requested_url,
        extraction_state="failed",
        media=MediaDetails(
            transcript_state="failed",
            error_code=outcome.error_code,
            error_message=outcome.error_message,
        ),
        error=PageError(code=outcome.error_code, message=outcome.error_message),
    )
    return _finish_page(state, page, (event,))


def http_finished(
    state: PipelineState, action: HttpText, outcome: HttpOutcome
) -> Transition:
    """Record the plain-HTTP page, or move on to media / the browser."""
    if isinstance(outcome, HttpFailure):
        event = stage_event(
            "http",
            "failed",
            ordinal=action.ordinal,
            url=outcome.requested_url,
            error_code=outcome.error_code,
            error_message=outcome.message,
        )
        return Transition(
            state, _after_http_text(state, action.url, action.ordinal), (event,)
        )

    page = _page_from_http(outcome)
    event = stage_event(
        "http",
        "completed",
        ordinal=action.ordinal,
        url=outcome.final_url,
        source=outcome.source,
        markdown_bytes=len(outcome.markdown.encode("utf-8")),
    )
    if _needs_transcript(state, outcome.markdown, action.url):
        # A short post on a media-capable host (for example a video tweet):
        # try the transcript, keeping this text as the fallback.
        keep = page if outcome.markdown else None
        action_ = TranscribeMedia(action.url, action.ordinal, text_page=keep)
        return Transition(state, action_, (event,))
    return _finish_page(state, page, (event,))


def _page_from_http(outcome: HttpSuccess) -> ExtractedPage:
    return ExtractedPage(
        requested_url=outcome.requested_url,
        final_url=outcome.final_url,
        title=outcome.title or None,
        extraction_state="extracted" if outcome.markdown else "empty",
        markdown=outcome.markdown,
    )


def _needs_transcript(state: PipelineState, markdown: str, url: str) -> bool:
    """Thin text on a media-capable host is a caption, not the content."""
    return (
        len(markdown) < THIN_TEXT_CHARS
        and state.media_enabled
        and is_transcribable_url(url)
    )


def _media_markdown(
    title: str,
    description: str,
    uploader: str | None,
    duration_s: int | None,
    platform: str | None,
    transcript: str,
) -> str:
    lines: list[str] = []
    if title:
        lines.append(f"# {title}")
    facts = [uploader, _format_duration(duration_s), platform]
    fact_line = " · ".join(fact for fact in facts if fact)
    if fact_line:
        lines.extend(("", fact_line))
    if description:
        lines.extend(("", description.strip()))
    if transcript:
        lines.extend(("", "## Transcript", "", transcript))
    return "\n".join(lines).strip()


def _format_duration(seconds: int | None) -> str | None:
    if seconds is None or seconds < 0:
        return None
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def relevance_finished(
    state: PipelineState, outcome: RelevanceOutcome
) -> Transition:
    candidate_count = len(state.hits)
    if isinstance(outcome, RelevanceFailure):
        event = stage_event(
            "relevance",
            "failed",
            candidate_count=candidate_count,
            error_code=outcome.error_code,
        )
        return Transition(state, _next_fetch(state), (event,))

    kept = [hit for hit in state.hits if hit["url"] in outcome.keep]
    dropped = [hit for hit in state.hits if hit["url"] not in outcome.keep]
    next_state = replace(state, hits=tuple(kept))
    events = [
        stage_event(
            "relevance",
            "completed",
            candidate_count=candidate_count,
            kept_count=len(kept),
            dropped_count=len(dropped),
            kept=[hit["url"] for hit in kept],
            dropped=[hit["url"] for hit in dropped],
        )
    ]

    if (
        len(kept) < state.request.max_results
        and state.searched_pages < state.request.max_pages
    ):
        page = state.searched_pages + 1
        events.append(
            trace_event(
                "relevance.backfill",
                page=page,
                kept_count=len(kept),
                wanted=state.request.max_results,
            )
        )
        return Transition(
            next_state,
            Pause(SearchPage(page=page, attempt=1), kind="page"),
            tuple(events),
        )
    return Transition(next_state, _next_fetch(next_state), tuple(events))


def action_started_event(
    state: PipelineState, action: ExecutableAction
) -> TraceEvent:
    if isinstance(action, SearchPage):
        return stage_event(
            "search", "started", page=action.page, attempt=action.attempt
        )
    if isinstance(action, FetchPage):
        return stage_event(
            "fetch",
            "started",
            ordinal=action.ordinal,
            url=action.url,
            attempt=action.attempt,
        )
    if isinstance(action, CleanPage):
        return stage_event(
            "extraction",
            "started",
            ordinal=action.ordinal,
            url=action.snapshot.final_url,
        )
    if isinstance(action, TranscribeMedia):
        return stage_event(
            "media",
            "started",
            ordinal=action.ordinal,
            url=action.url,
        )
    if isinstance(action, HttpText):
        return stage_event(
            "http",
            "started",
            ordinal=action.ordinal,
            url=action.url,
        )
    if isinstance(action, FilterHits):
        return stage_event(
            "relevance", "started", candidate_count=len(state.hits)
        )
    raise TypeError(f"unsupported action: {type(action).__name__}")


def build_response(state: PipelineState) -> ExtractResponse:
    pages = list(state.pages)
    counts = _counts(pages)
    outcome: RequestOutcome = (
        "completed_with_errors" if counts.failed else "completed"
    )
    return ExtractResponse(
        request_id=str(state.request_id),
        outcome=outcome,
        pages=pages,
        counts=counts,
    )


def _next_fetch(
    state: PipelineState,
) -> FetchPage | TranscribeMedia | HttpText | Finish:
    """Next page to fetch, capped at max_results."""
    if state.mode == "url":
        return Finish()
    if state.next_hit >= min(len(state.hits), state.request.max_results):
        return Finish()
    hit = state.hits[state.next_hit]
    return _next_action(state, hit["url"], state.next_hit + 1)


def _next_action(
    state: PipelineState, url: str, ordinal: int
) -> HttpText | TranscribeMedia | FetchPage:
    """Media-only hosts go straight to yt-dlp; everything else gets curl first."""
    if is_media_url(url):
        if state.media_enabled:
            return TranscribeMedia(url, ordinal)
        return _browse(url, ordinal)
    if state.http_text_enabled:
        return HttpText(url, ordinal)
    return _browse(url, ordinal)


def _after_http_text(
    state: PipelineState, url: str, ordinal: int
) -> TranscribeMedia | FetchPage:
    """Where to go when the cheap HTTP read came up short."""
    if state.media_enabled and is_transcribable_url(url):
        return TranscribeMedia(url, ordinal)
    return _browse(url, ordinal)


def _browse(url: str, ordinal: int) -> FetchPage:
    return FetchPage(url=url, ordinal=ordinal, attempt=1)


def _finish_page(
    state: PipelineState, page: ExtractedPage, events: tuple[TraceEvent, ...]
) -> Transition:
    """Record a finished page and move on to the next hit."""
    next_state = _page_finished(state, page)
    return Transition(next_state, _next_fetch(next_state), events)


def _page_finished(
    state: PipelineState, page: ExtractedPage
) -> PipelineState:
    return replace(
        state,
        pages=state.pages + (page,),
        next_hit=state.next_hit + 1,
    )


def _hit_details(hits: Sequence[SearchHit]) -> list[dict[str, object]]:
    return [
        {
            "url": hit["url"],
            "title": hit["title"],
            "engines": hit["engines"],
            "category": hit["category"],
            "score": hit["score"],
        }
        for hit in hits
    ]


def _fetch_details(
    outcome: FetchOutcome, ordinal: int, attempt: int
) -> dict[str, object]:
    details: dict[str, object] = {
        "ordinal": ordinal,
        "attempt": attempt,
        "requested_url": outcome.requested_url,
        "warnings": list(outcome.warnings),
    }
    if isinstance(outcome, PageSnapshot):
        details["final_url"] = outcome.final_url
        details["status_code"] = outcome.status_code
        details["content_type"] = outcome.content_type
        details["render_state"] = outcome.render_state
        details["html_bytes"] = len(outcome.raw_page_html.encode("utf-8"))
    else:
        details["error_code"] = outcome.error_code
        details["message"] = outcome.message
    return details


def _counts(pages: Sequence[ExtractedPage]) -> Counts:
    """Tally finished pages. ``fetched`` counts pages a transport answered."""
    states = [page.extraction_state for page in pages]
    return Counts(
        selected=len(pages),
        fetched=sum(state != "failed" for state in states),
        extracted=states.count("extracted"),
        empty=states.count("empty"),
        failed=states.count("failed"),
        transcribed=sum(
            page.media is not None
            and page.media.transcript_state == "extracted"
            for page in pages
        ),
    )
