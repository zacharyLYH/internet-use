import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app import stt
from app.cleaner import CleanFailure, CleanOutcome
from app.defaults import (
    FETCH_TIMEOUT_S,
    HTTP_TIMEOUT_S,
    LLM_FILTER_TIMEOUT_S,
    MEDIA_MAX_DURATION_S,
    MEDIA_TIMEOUT_S,
    REQUEST_TIMEOUT_S,
    SEARCH_TIMEOUT_S,
    STT_TIMEOUT_S,
)
from app.envconfig import EnvOverride, read_overrides
from app.fetcher import FetchOutcome, PageSnapshot, RenderState, WarningCode
from app.httpfetch import HttpFailure, HttpOutcome, HttpSuccess
from app.linkfilter import low_value_result_reason
from app.media import (
    MediaFailure,
    MediaOutcome,
    TranscriptSource,
    TranscriptState,
    is_media_url,
    is_transcribable_url,
)
from app.parser import SearchHit, parse_search_response
from app.ranking import rank_hits
from app.relevance import (
    RelevanceFailure,
    RelevanceOutcome,
    is_configured,
)
from app.search import SearchError
from app.tracer import TraceEvent, request_event, stage_event, trace_event
from app.urls import is_valid_http_url, url_key

ExtractionState = Literal["extracted", "empty", "failed"]
RequestOutcome = Literal["completed", "completed_with_errors"]
Mode = Literal["query", "url"]
PauseKind = Literal["page", "retry"]

RETRYABLE_FETCH = frozenset({"network_error", "navigation_timeout"})

# Text shorter than this is treated as a caption, not the page content.
THIN_TEXT_CHARS = 600

_ENV_OVERRIDES: dict[str, EnvOverride] = {
    "search_timeout_s": EnvOverride("SEARCH_TIMEOUT_S", float),
    "fetch_timeout_s": EnvOverride("FETCH_TIMEOUT_S", float),
    "search_retries": EnvOverride("SEARCH_RETRIES", int),
    "fetch_retries": EnvOverride("FETCH_RETRIES", int),
    "retry_backoff_s": EnvOverride("RETRY_BACKOFF_S", float),
    "page_delay_min_s": EnvOverride("PAGE_DELAY_MIN_S", float),
    "page_delay_max_s": EnvOverride("PAGE_DELAY_MAX_S", float),
    "llm_filter_timeout_s": EnvOverride("LLM_FILTER_TIMEOUT_S", float),
    "stt_timeout_s": EnvOverride("STT_TIMEOUT_S", float),
    "media_timeout_s": EnvOverride("MEDIA_TIMEOUT_S", float),
    "media_duration_max_s": EnvOverride("MAX_MEDIA_DURATION_S", int),
    "http_timeout_s": EnvOverride("HTTP_TIMEOUT_S", float),
    "http_text_enabled": EnvOverride("HTTP_TEXT_ENABLED", lambda raw: raw != "0"),
    "domain_wait_s": EnvOverride("DOMAIN_WAIT_S", float),
    "request_timeout_s": EnvOverride("REQUEST_TIMEOUT_S", float),
    "fetch_parallelism": EnvOverride("FETCH_PARALLELISM", int),
    "rank_cat_penalty": EnvOverride("RANK_CAT_PENALTY", float),
    "rank_host_penalty": EnvOverride("RANK_HOST_PENALTY", float),
    "rank_engine_alpha": EnvOverride("RANK_ENGINE_ALPHA", float),
    "rank_recency_halflife_days": EnvOverride("RANK_RECENCY_HALFLIFE_DAYS", float),
    "rank_recency_beta": EnvOverride("RANK_RECENCY_BETA", float),
}


@dataclass(frozen=True, slots=True)
class OrchestratorConfig:
    search_timeout_s: float = SEARCH_TIMEOUT_S
    fetch_timeout_s: float = FETCH_TIMEOUT_S
    search_retries: int = 2
    fetch_retries: int = 1
    retry_backoff_s: float = 0.25
    page_delay_min_s: float = 0.5
    page_delay_max_s: float = 1.0
    llm_filter_enabled: bool = False
    llm_filter_timeout_s: float = LLM_FILTER_TIMEOUT_S
    stt_enabled: bool = False
    stt_timeout_s: float = STT_TIMEOUT_S
    stt_language: str = ""
    media_timeout_s: float = MEDIA_TIMEOUT_S
    media_duration_max_s: int = MEDIA_MAX_DURATION_S
    http_timeout_s: float = HTTP_TIMEOUT_S
    http_text_enabled: bool = True
    domain_wait_s: float = 10.0
    request_timeout_s: float = REQUEST_TIMEOUT_S
    fetch_parallelism: int = 5
    rank_cat_penalty: float = 0.15
    rank_host_penalty: float = 0.25
    rank_engine_alpha: float = 0.1
    rank_recency_halflife_days: float = 90.0
    rank_recency_beta: float = 0.2

    def __post_init__(self) -> None:
        positive = {
            "search_timeout_s": self.search_timeout_s,
            "fetch_timeout_s": self.fetch_timeout_s,
            "llm_filter_timeout_s": self.llm_filter_timeout_s,
            "stt_timeout_s": self.stt_timeout_s,
            "media_timeout_s": self.media_timeout_s,
            "http_timeout_s": self.http_timeout_s,
            "domain_wait_s": self.domain_wait_s,
            "request_timeout_s": self.request_timeout_s,
        }
        non_negative = {
            "search_retries": self.search_retries,
            "fetch_retries": self.fetch_retries,
            "retry_backoff_s": self.retry_backoff_s,
            "page_delay_min_s": self.page_delay_min_s,
            "page_delay_max_s": self.page_delay_max_s,
            "rank_cat_penalty": self.rank_cat_penalty,
            "rank_host_penalty": self.rank_host_penalty,
            "rank_engine_alpha": self.rank_engine_alpha,
            "rank_recency_halflife_days": self.rank_recency_halflife_days,
            "rank_recency_beta": self.rank_recency_beta,
        }
        if self.fetch_parallelism < 1:
            raise ValueError("fetch_parallelism must be >= 1")
        for name, configured_value in positive.items():
            if configured_value <= 0:
                raise ValueError(f"{name} must be > 0")
        for name, configured_value in non_negative.items():
            if configured_value < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.media_duration_max_s < 1:
            raise ValueError("media_duration_max_s must be >= 1")
        if self.page_delay_min_s > self.page_delay_max_s:
            raise ValueError("page_delay_min_s must be <= page_delay_max_s")

    @classmethod
    def from_env(cls) -> Self:
        """Defaults live on the dataclass; the environment only overrides them."""
        return replace(
            cls(),
            llm_filter_enabled=is_configured(),
            stt_enabled=stt.is_configured(),
            stt_language=stt.language() or "",
            **read_overrides(_ENV_OVERRIDES),
        )


class ExtractRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str | None = None
    url: str | None = None
    urls: list[str] = Field(default_factory=list)
    max_results: int = Field(default=5, ge=1, le=20)
    max_pages: int = Field(default=3, ge=1, le=10)


def worst_case_seconds(
    request: ExtractRequest, config: OrchestratorConfig
) -> float:
    """Longest the timeout-bounded stages can take for this request shape.

    Search pages run one after another; result pages run in parallel waves of
    ``fetch_parallelism`` (same-host contention and cleaning can only eat the
    rest of the request deadline). A request deadline below this budget makes
    the per-stage timeouts unreachable.
    """
    search_seconds = request.max_pages * (
        config.search_timeout_s * (config.search_retries + 1)
        + _retry_seconds(config.retry_backoff_s, config.search_retries)
    )
    search_seconds += (request.max_pages - 1) * config.page_delay_max_s
    relevance_seconds = (
        request.max_pages * config.llm_filter_timeout_s
        if config.llm_filter_enabled
        else 0.0
    )

    # One page can try HTTP, then transcription, then the browser; each network
    # stage may also wait its turn for the host.
    page_seconds = config.fetch_timeout_s * (config.fetch_retries + 1)
    page_seconds += _retry_seconds(config.retry_backoff_s, config.fetch_retries)
    page_seconds += 3 * config.domain_wait_s
    if config.http_text_enabled:
        page_seconds += config.http_timeout_s
    if config.stt_enabled:
        page_seconds += config.media_timeout_s

    waves = math.ceil(request.max_results / config.fetch_parallelism)
    fetch_seconds = waves * (page_seconds + config.page_delay_max_s)
    return search_seconds + relevance_seconds + fetch_seconds


def _retry_seconds(backoff_s: float, retries: int) -> float:
    return backoff_s * retries * (retries + 1) / 2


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
class FetchTarget:
    url: str
    ordinal: int


@dataclass(frozen=True, slots=True)
class FetchBatch:
    targets: tuple[FetchTarget, ...]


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
    SearchPage
    | FetchPage
    | FetchBatch
    | CleanPage
    | FilterHits
    | TranscribeMedia
    | HttpText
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
    query_text = (request.query or "").strip()
    seed_urls = _seed_urls(request)
    if not query_text and not seed_urls:
        raise PipelineError(
            "invalid_request",
            "One of query or url is required.",
            400,
        )
    invalid_url = next(
        (url for url in seed_urls if not is_valid_http_url(url)), None
    )
    if invalid_url is not None:
        invalid_url_error = PipelineError(
            "invalid_request",
            "url must be an absolute http(s) URL without credentials.",
            400,
        )
        empty_state = PipelineState(
            request_id=request_id,
            request=request,
            mode="url" if not query_text else "query",
        )
        return Transition(empty_state, Fail(invalid_url_error), ())

    # Seed urls alongside a query are direct-fetch targets: search runs on the
    # query and the seeds are fetched in the same batch as the search hits.
    mode: Mode = "query" if query_text else "url"
    trace_details: dict[str, object] = {"mode": mode}
    if mode == "query":
        trace_details["query"] = query_text[:500]
        trace_details["max_results"] = request.max_results
        trace_details["max_pages"] = request.max_pages
        if seed_urls:
            trace_details["seed_urls"] = seed_urls[:20]
    else:
        trace_details["url"] = seed_urls[0][:2000]
    start_events = (request_event("started", **trace_details),)
    media_enabled = config is not None and config.stt_enabled
    http_text_enabled = config is not None and config.http_text_enabled
    initial_state = PipelineState(
        request_id=request_id,
        request=request,
        mode=mode,
        media_enabled=media_enabled,
        http_text_enabled=http_text_enabled,
    )

    if mode == "query":
        return Transition(initial_state, SearchPage(page=1, attempt=1), start_events)
    return Transition(
        initial_state,
        FetchBatch(
            tuple(FetchTarget(url, ordinal) for ordinal, url in enumerate(seed_urls, 1))
        ),
        start_events,
    )


def search_succeeded(
    state: PipelineState,
    action: SearchPage,
    search_response: Mapping[str, Any],
    config: OrchestratorConfig,
) -> Transition:
    raw_results = search_response.get("results")
    result_count = len(raw_results) if isinstance(raw_results, list) else 0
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
        parsed_hits = parse_search_response(search_response)
    except ValueError:
        events.append(
            stage_event(
                "normalization",
                "failed",
                page=action.page,
                error_code="normalization_failed",
            )
        )
        normalization_error = PipelineError(
            "normalization_failed", "Search response could not be normalized."
        )
        return Transition(state, Fail(normalization_error), tuple(events))

    kept_hits: list[SearchHit] = []
    rejected: list[dict[str, str]] = []
    for candidate_hit in parsed_hits:
        rejection_reason = low_value_result_reason(
            candidate_hit["url"],
            candidate_hit["title"],
            candidate_hit["snippet"],
            state.query_text,
        )
        if rejection_reason is None:
            kept_hits.append(candidate_hit)
        else:
            rejected.append({"url": candidate_hit["url"], "reason": rejection_reason})
    merged_hits, added_hits = _merge_hits(state, kept_hits)
    events.append(
        stage_event(
            "normalization",
            "completed",
            page=action.page,
            selected_count=len(added_hits),
            low_value_count=len(parsed_hits) - len(kept_hits),
            rejected=rejected,
            selected=_hit_details(added_hits),
        )
    )
    next_state = replace(
        state,
        hits=tuple(merged_hits),
        seen_urls=state.seen_urls
        | {_dedupe_key(candidate_hit) for candidate_hit in added_hits},
        searched_pages=action.page,
    )
    next_state, next_action = _next_after_search(
        next_state, action, added_hits, config, search_had_results=bool(parsed_hits)
    )
    return Transition(next_state, next_action, tuple(events))


def _merge_hits(
    state: PipelineState, candidate_hits: Sequence[SearchHit]
) -> tuple[list[SearchHit], list[SearchHit]]:
    """Append unseen candidates; return (all hits, new hits).

    No cap here: ranking below needs the whole pool to choose from.
    """
    merged_hits = list(state.hits)
    seen_keys = set(state.seen_urls)
    added_hits: list[SearchHit] = []
    for candidate_hit in candidate_hits:
        dedupe_key = _dedupe_key(candidate_hit)
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        merged_hits.append(candidate_hit)
        added_hits.append(candidate_hit)
    return merged_hits, added_hits


def _dedupe_key(candidate_hit: SearchHit) -> str:
    """Canonical URL so the same page is not fetched twice across search pages."""
    return url_key(candidate_hit["url"]) or candidate_hit["url"]


def _next_after_search(
    state: PipelineState,
    search_action: SearchPage,
    added_hits: Sequence[SearchHit],
    config: OrchestratorConfig,
    *,
    search_had_results: bool,
) -> tuple[PipelineState, Action]:
    """Page again for more results, or rank the pool and move on to filtering."""
    wants_more = (
        len(state.hits) < state.request.max_results
        and search_action.page < state.request.max_pages
    )
    if wants_more and (added_hits or search_had_results):
        return state, Pause(
            SearchPage(page=search_action.page + 1, attempt=1), kind="page"
        )
    ranked_state = _rank_and_cap(state, config)
    if config.llm_filter_enabled and len(ranked_state.hits) > 1:
        return ranked_state, FilterHits()
    return ranked_state, _next_fetch(ranked_state)


def _rank_and_cap(state: PipelineState, config: OrchestratorConfig) -> PipelineState:
    """Order the whole deduped pool, then keep the first max_results."""
    ranked_hits = rank_hits(
        state.hits,
        now=datetime.now(timezone.utc),
        cat_penalty=config.rank_cat_penalty,
        host_penalty=config.rank_host_penalty,
        engine_alpha=config.rank_engine_alpha,
        recency_halflife_days=config.rank_recency_halflife_days,
        recency_beta=config.rank_recency_beta,
    )
    return replace(state, hits=tuple(ranked_hits[: state.request.max_results]))


def search_failed(
    state: PipelineState,
    action: SearchPage,
    search_error: SearchError,
    config: OrchestratorConfig,
) -> Transition:
    stage_events = [
        stage_event(
            "search",
            "failed",
            page=action.page,
            attempt=action.attempt,
            error_code="search_failed",
            retryable=search_error.retryable,
        )
    ]
    if search_error.retryable and action.attempt < config.search_retries + 1:
        retry_event = trace_event(
            "retry.scheduled",
            stage="search",
            page=action.page,
            attempt=action.attempt + 1,
        )
        stage_events.append(retry_event)
        retry_action = SearchPage(page=action.page, attempt=action.attempt + 1)
        pause_action = Pause(retry_action, kind="retry", attempt=action.attempt)
        return Transition(state, pause_action, tuple(stage_events))
    pipeline_error = PipelineError("search_failed", "Search request failed.")
    return Transition(state, Fail(pipeline_error), tuple(stage_events))


def fetch_finished(
    state: PipelineState,
    action: FetchPage,
    fetch_outcome: FetchOutcome,
    config: OrchestratorConfig,
) -> Transition:
    if isinstance(fetch_outcome, PageSnapshot):
        stage_phase = "completed"
    else:
        stage_phase = "failed"
    trace_details = _fetch_details(fetch_outcome, action.ordinal, action.attempt)
    stage_events = [stage_event("fetch", stage_phase, **trace_details)]

    if isinstance(fetch_outcome, PageSnapshot):
        return Transition(
            state, CleanPage(fetch_outcome, action.ordinal), tuple(stage_events)
        )

    can_retry = fetch_outcome.error_code in RETRYABLE_FETCH
    if can_retry and action.attempt < config.fetch_retries + 1:
        retry_event = trace_event(
            "retry.scheduled",
            stage="fetch",
            ordinal=action.ordinal,
            attempt=action.attempt + 1,
        )
        stage_events.append(retry_event)
        retry_action = FetchPage(action.url, action.ordinal, action.attempt + 1)
        pause_action = Pause(retry_action, kind="retry", attempt=action.attempt)
        return Transition(state, pause_action, tuple(stage_events))

    return _finish_page(
        state,
        failed_page(fetch_outcome.requested_url, fetch_outcome.error_code, fetch_outcome.message),
        tuple(stage_events),
    )


def failed_page(requested_url: str, error_code: str, message: str) -> ExtractedPage:
    return ExtractedPage(
        requested_url=requested_url,
        extraction_state="failed",
        error=PageError(code=error_code, message=message),
    )


def clean_finished(
    state: PipelineState, action: CleanPage, clean_outcome: CleanOutcome
) -> Transition:
    page_snapshot = action.snapshot
    if isinstance(clean_outcome, CleanFailure):
        stage_event_record = stage_event(
            "extraction",
            "failed",
            ordinal=action.ordinal,
            url=page_snapshot.final_url,
            error_code=clean_outcome.error_code,
        )
        extracted_page = _page_from_snapshot(
            page_snapshot,
            extraction_state="failed",
            error=PageError(code=clean_outcome.error_code, message=clean_outcome.message),
        )
    else:
        stage_event_record = stage_event(
            "extraction",
            "completed",
            ordinal=action.ordinal,
            url=page_snapshot.final_url,
            extraction_state=clean_outcome.extraction_state,
            source_html_bytes=clean_outcome.source_html_bytes,
            markdown_bytes=clean_outcome.markdown_bytes,
        )
        extracted_page = _page_from_snapshot(
            page_snapshot,
            extraction_state=clean_outcome.extraction_state,
            markdown=clean_outcome.markdown_content,
        )

    return _finish_page(state, extracted_page, (stage_event_record,))


def _page_from_snapshot(
    page_snapshot: PageSnapshot,
    *,
    extraction_state: ExtractionState,
    markdown: str = "",
    error: PageError | None = None,
) -> ExtractedPage:
    return ExtractedPage(
        requested_url=page_snapshot.requested_url,
        final_url=page_snapshot.final_url,
        title=page_snapshot.title,
        status_code=page_snapshot.status_code,
        content_type=page_snapshot.content_type,
        render_state=page_snapshot.render_state,
        warnings=list(page_snapshot.warnings),
        extraction_state=extraction_state,
        markdown=markdown,
        error=error,
    )


def media_finished(
    state: PipelineState, action: TranscribeMedia, media_outcome: MediaOutcome
) -> Transition:
    if isinstance(media_outcome, MediaFailure):
        return _media_failed(state, action, media_outcome)

    media_metadata = media_outcome.metadata
    page_markdown = _media_markdown(
        media_metadata.title,
        media_metadata.description,
        media_metadata.uploader,
        media_metadata.duration_s,
        media_metadata.platform,
        media_outcome.transcript,
    )
    stage_event_record = stage_event(
        "media",
        "completed",
        ordinal=action.ordinal,
        url=media_metadata.final_url,
        duration_s=media_metadata.duration_s,
        transcript_source=media_outcome.transcript_source,
        transcript_state=media_outcome.transcript_state,
        transcript_chars=len(media_outcome.transcript),
        error_code=media_outcome.error_code,
        error_message=media_outcome.error_message,
    )
    extracted_page = ExtractedPage(
        requested_url=media_metadata.requested_url,
        final_url=media_metadata.final_url,
        title=media_metadata.title or None,
        extraction_state="extracted" if page_markdown else "empty",
        markdown=page_markdown,
        media=MediaDetails(
            platform=media_metadata.platform,
            duration_s=media_metadata.duration_s,
            transcript_source=media_outcome.transcript_source,
            transcript_state=media_outcome.transcript_state,
            transcript_chars=len(media_outcome.transcript),
            error_code=media_outcome.error_code,
            error_message=media_outcome.error_message,
        ),
    )
    return _finish_page(state, extracted_page, (stage_event_record,))


def _media_failed(
    state: PipelineState, action: TranscribeMedia, media_failure: MediaFailure
) -> Transition:
    """Keep earlier prose, try the browser for text hosts, else fail the page."""
    stage_event_record = stage_event(
        "media",
        "failed",
        ordinal=action.ordinal,
        url=action.url,
        error_code=media_failure.error_code,
        error_message=media_failure.error_message,
    )
    if action.text_page is not None:
        return _finish_page(state, action.text_page, (stage_event_record,))
    if is_transcribable_url(action.url) and not is_media_url(action.url):
        # A text-first host: the browser may still render something.
        return Transition(state, _browse(action.url, action.ordinal), (stage_event_record,))
    extracted_page = ExtractedPage(
        requested_url=media_failure.requested_url,
        extraction_state="failed",
        media=MediaDetails(
            transcript_state="failed",
            error_code=media_failure.error_code,
            error_message=media_failure.error_message,
        ),
        error=PageError(code=media_failure.error_code, message=media_failure.error_message),
    )
    return _finish_page(state, extracted_page, (stage_event_record,))


def http_finished(
    state: PipelineState, action: HttpText, http_outcome: HttpOutcome
) -> Transition:
    """Record the plain-HTTP page, or move on to media / the browser."""
    if isinstance(http_outcome, HttpFailure):
        stage_event_record = stage_event(
            "http",
            "failed",
            ordinal=action.ordinal,
            url=http_outcome.requested_url,
            error_code=http_outcome.error_code,
            error_message=http_outcome.message,
        )
        return Transition(
            state, _after_http_text(state, action.url, action.ordinal), (stage_event_record,)
        )

    extracted_page = _page_from_http(http_outcome)
    stage_event_record = stage_event(
        "http",
        "completed",
        ordinal=action.ordinal,
        url=http_outcome.final_url,
        source=http_outcome.source,
        markdown_bytes=len(http_outcome.markdown.encode("utf-8")),
    )
    if _needs_transcript(state, http_outcome.markdown, action.url):
        fallback_page = extracted_page if http_outcome.markdown else None
        transcribe_action = TranscribeMedia(
            action.url, action.ordinal, text_page=fallback_page
        )
        return Transition(state, transcribe_action, (stage_event_record,))
    return _finish_page(state, extracted_page, (stage_event_record,))


def _page_from_http(http_success: HttpSuccess) -> ExtractedPage:
    return ExtractedPage(
        requested_url=http_success.requested_url,
        final_url=http_success.final_url,
        title=http_success.title or None,
        extraction_state="extracted" if http_success.markdown else "empty",
        markdown=http_success.markdown,
    )


def _needs_transcript(state: PipelineState, page_markdown: str, requested_url: str) -> bool:
    """Thin text on a media-capable host is a caption, not the content."""
    return (
        len(page_markdown) < THIN_TEXT_CHARS
        and state.media_enabled
        and is_transcribable_url(requested_url)
    )


def _media_markdown(
    media_title: str,
    description: str,
    uploader: str | None,
    duration_s: int | None,
    platform: str | None,
    transcript: str,
) -> str:
    markdown_lines: list[str] = []
    if media_title:
        markdown_lines.append(f"# {media_title}")
    fact_parts = [uploader, _format_duration(duration_s), platform]
    fact_line = " · ".join(fact_text for fact_text in fact_parts if fact_text)
    if fact_line:
        markdown_lines.extend(("", fact_line))
    if description:
        markdown_lines.extend(("", description.strip()))
    if transcript:
        markdown_lines.extend(("", "## Transcript", "", transcript))
    return "\n".join(markdown_lines).strip()


def _format_duration(total_seconds: int | None) -> str | None:
    if total_seconds is None or total_seconds < 0:
        return None
    hours_part, remaining_seconds = divmod(total_seconds, 3600)
    minutes_part, seconds_part = divmod(remaining_seconds, 60)
    if hours_part:
        return f"{hours_part}:{minutes_part:02d}:{seconds_part:02d}"
    return f"{minutes_part}:{seconds_part:02d}"


def relevance_finished(
    state: PipelineState, relevance_outcome: RelevanceOutcome
) -> Transition:
    candidate_count = len(state.hits)
    if isinstance(relevance_outcome, RelevanceFailure):
        event = stage_event(
            "relevance",
            "failed",
            candidate_count=candidate_count,
            error_code=relevance_outcome.error_code,
        )
        return Transition(state, _next_fetch(state), (event,))

    kept = [hit for hit in state.hits if hit["url"] in relevance_outcome.keep]
    dropped = [hit for hit in state.hits if hit["url"] not in relevance_outcome.keep]
    filtered_state = replace(state, hits=tuple(kept))
    stage_events = [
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
        stage_events.append(
            trace_event(
                "relevance.backfill",
                page=page,
                kept_count=len(kept),
                wanted=state.request.max_results,
            )
        )
        return Transition(
            filtered_state,
            Pause(SearchPage(page=page, attempt=1), kind="page"),
            tuple(stage_events),
        )
    return Transition(filtered_state, _next_fetch(filtered_state), tuple(stage_events))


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
    extracted_pages = list(state.pages)
    page_counts = _counts(extracted_pages)
    outcome: RequestOutcome = (
        "completed_with_errors" if page_counts.failed else "completed"
    )
    return ExtractResponse(
        request_id=str(state.request_id),
        outcome=outcome,
        pages=extracted_pages,
        counts=page_counts,
    )


def _seed_urls(request: ExtractRequest) -> list[str]:
    """Direct-fetch targets: the single ``url`` plus any ``urls``, deduped."""
    seeds: list[str] = []
    single_url = (request.url or "").strip()
    if single_url:
        seeds.append(single_url)
    for candidate in request.urls:
        stripped = candidate.strip()
        if stripped and stripped not in seeds:
            seeds.append(stripped)
    return seeds


def _next_fetch(state: PipelineState) -> FetchBatch | Finish:
    """Every remaining hit as one concurrent batch, capped at max_results.

    Direct-fetch seed urls lead the batch, then the search hits follow in rank
    order. Seeds share the batch's deadlines, per-host locks, and page cap.
    """
    if state.mode == "url":
        return Finish()
    targets: list[FetchTarget] = [
        FetchTarget(url, ordinal)
        for ordinal, url in enumerate(_seed_urls(state.request), 1)
    ]
    wanted_hits = state.hits[state.next_hit : min(len(state.hits), state.request.max_results)]
    for hit in wanted_hits:
        targets.append(FetchTarget(hit["url"], len(targets) + 1))
    if not targets:
        return Finish()
    return FetchBatch(tuple(targets))


def batch_finished(
    state: PipelineState,
    pages: Sequence[ExtractedPage],
    events: tuple[TraceEvent, ...] = (),
) -> Transition:
    """Record a batch's pages, already ordered by ordinal."""
    next_hit = min(len(state.hits), state.request.max_results)
    return Transition(
        replace(state, pages=state.pages + tuple(pages), next_hit=next_hit),
        Finish(),
        events,
    )


def next_page_action(
    state: PipelineState, requested_url: str, ordinal: int
) -> HttpText | TranscribeMedia | FetchPage:
    """Media-only hosts go straight to yt-dlp; everything else gets curl first."""
    if is_media_url(requested_url):
        if state.media_enabled:
            return TranscribeMedia(requested_url, ordinal)
        return _browse(requested_url, ordinal)
    if state.http_text_enabled:
        return HttpText(requested_url, ordinal)
    return _browse(requested_url, ordinal)


def _after_http_text(
    state: PipelineState, requested_url: str, ordinal: int
) -> TranscribeMedia | FetchPage:
    if state.media_enabled and is_transcribable_url(requested_url):
        return TranscribeMedia(requested_url, ordinal)
    return _browse(requested_url, ordinal)


def _browse(requested_url: str, ordinal: int) -> FetchPage:
    return FetchPage(url=requested_url, ordinal=ordinal, attempt=1)


def _finish_page(
    state: PipelineState, extracted_page: ExtractedPage, stage_events: tuple[TraceEvent, ...]
) -> Transition:
    """Record a finished page. The enclosing batch owns what comes next."""
    return Transition(
        replace(state, pages=state.pages + (extracted_page,)), Finish(), stage_events
    )


def _hit_details(search_hits: Sequence[SearchHit]) -> list[dict[str, object]]:
    return [
        {
            "url": search_hit["url"],
            "title": search_hit["title"],
            "engines": search_hit["engines"],
            "category": search_hit["category"],
            "score": search_hit["score"],
        }
        for search_hit in search_hits
    ]


def _fetch_details(
    fetch_outcome: FetchOutcome, ordinal: int, attempt: int
) -> dict[str, object]:
    trace_details: dict[str, object] = {
        "ordinal": ordinal,
        "attempt": attempt,
        "requested_url": fetch_outcome.requested_url,
        "warnings": list(fetch_outcome.warnings),
    }
    if isinstance(fetch_outcome, PageSnapshot):
        trace_details["final_url"] = fetch_outcome.final_url
        trace_details["status_code"] = fetch_outcome.status_code
        trace_details["content_type"] = fetch_outcome.content_type
        trace_details["render_state"] = fetch_outcome.render_state
        trace_details["html_bytes"] = len(fetch_outcome.raw_page_html.encode("utf-8"))
    else:
        trace_details["error_code"] = fetch_outcome.error_code
        trace_details["message"] = fetch_outcome.message
    return trace_details


def _counts(extracted_pages: Sequence[ExtractedPage]) -> Counts:
    """Tally finished pages. ``fetched`` counts pages a transport answered."""
    extraction_states = [extracted_page.extraction_state for extracted_page in extracted_pages]
    return Counts(
        selected=len(extracted_pages),
        fetched=sum(state != "failed" for state in extraction_states),
        extracted=extraction_states.count("extracted"),
        empty=extraction_states.count("empty"),
        failed=extraction_states.count("failed"),
        transcribed=sum(
            extracted_page.media is not None
            and extracted_page.media.transcript_state == "extracted"
            for extracted_page in extracted_pages
        ),
    )
