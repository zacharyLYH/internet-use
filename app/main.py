import logging
import tempfile
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Self
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import RequestResponseEndpoint

from app import stt
from app.auth import is_authorized, load_api_keys
from app.envconfig import EnvOverride, read_overrides
from app.fetcher import shutdown_fetcher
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
    worst_case_seconds,
)
from app.text import one_line
from app.tracer import (
    DEFAULT_TRACE_DB_PATH,
    TraceError,
    close_tracer,
    init_tracer,
    write_event,
)
from app.linkfilter import strip_query_filler
from app.urls import extract_urls, parse_lenient_url

logger = logging.getLogger(__name__)

# Stands in for a chat model name: the extraction pipeline is the "model".
DEFAULT_CHAT_MODEL = "internet-use"
MAX_TRACED_VALIDATION_ERRORS = 10

_ENV_OVERRIDES: dict[str, EnvOverride] = {
    "trace_db_path": EnvOverride("TRACE_DB_PATH", Path),
    "api_keys_file": EnvOverride("API_KEYS_FILE", Path),
    "queue_max_size": EnvOverride("QUEUE_MAX_SIZE", int),
    "queue_wait_s": EnvOverride("QUEUE_WAIT_S", float),
    "max_request_bytes": EnvOverride("MAX_REQUEST_BYTES", int),
    "max_audio_bytes": EnvOverride("MAX_AUDIO_BYTES", int),
}


@dataclass(frozen=True, slots=True)
class AppSettings:
    trace_db_path: Path = DEFAULT_TRACE_DB_PATH
    api_keys_file: Path = Path("data/api_keys.txt")
    queue_max_size: int = 100
    queue_wait_s: float = 30.0
    max_request_bytes: int = 1_000_000
    max_audio_bytes: int = 25_000_000

    def __post_init__(self) -> None:
        if self.queue_max_size < 1:
            raise ValueError("queue_max_size must be >= 1")
        if self.queue_wait_s <= 0:
            raise ValueError("queue_wait_s must be > 0")
        if self.max_request_bytes < 1:
            raise ValueError("max_request_bytes must be >= 1")
        if self.max_audio_bytes < 1:
            raise ValueError("max_audio_bytes must be >= 1")

    @classmethod
    def from_env(cls) -> Self:
        """Defaults live on the dataclass; the environment only overrides them."""
        return replace(cls(), **read_overrides(_ENV_OVERRIDES))


class ApiError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class Health(BaseModel):
    status: str


class ChatContentPart(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str
    text: str | None = None


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[ChatContentPart] | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    max_results: int | None = Field(default=None, ge=1, le=20)
    max_pages: int | None = Field(default=None, ge=1, le=10)


class ChatCompletionMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatCompletionMessage
    finish_reason: Literal["stop"] = "stop"


class ChatCompletionUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponse(BaseModel):
    """The OpenAI chat-completion envelope, carrying only the rendered Markdown.

    Per-page diagnostics go to the trace database instead of the response.
    """

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: ChatCompletionUsage = Field(default_factory=ChatCompletionUsage)


class TranscriptionResponse(BaseModel):
    text: str


def create_app(
    app_settings: AppSettings | None = None,
    orchestrator_config: OrchestratorConfig | None = None,
) -> FastAPI:
    resolved_settings = app_settings or AppSettings.from_env()
    orchestrator_settings = orchestrator_config or OrchestratorConfig.from_env()
    _ensure_timeout_budget(resolved_settings, orchestrator_settings)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        try:
            init_tracer(resolved_settings.trace_db_path)
            api_keys = load_api_keys(resolved_settings.api_keys_file)
        except Exception:
            close_tracer()
            raise
        request_queue = RequestQueue(
            Orchestrator(orchestrator_settings),
            max_size=resolved_settings.queue_max_size,
            wait_s=resolved_settings.queue_wait_s,
            request_timeout_s=orchestrator_settings.request_timeout_s,
            on_worker_stop=shutdown_fetcher,
        )
        request_queue.start()
        fastapi_app.state.api_keys = api_keys
        fastapi_app.state.request_queue = request_queue
        fastapi_app.state.settings = resolved_settings
        try:
            yield
        finally:
            request_queue.stop()
            close_tracer()

    fastapi_app = FastAPI(title="internet-use", lifespan=lifespan)

    @fastapi_app.middleware("http")
    async def ingress(
        request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        return await _ingress(request, call_next, resolved_settings)

    @fastapi_app.exception_handler(ApiError)
    async def api_error_handler(request: Request, error: ApiError) -> JSONResponse:
        return _error_response(
            error.status_code, _request_id(request), error.code, error.message
        )

    @fastapi_app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, error: RequestValidationError
    ) -> JSONResponse:
        request_id = _request_id(request)
        trace_failure = await _record(
            request_id,
            "request.validation_failed",
            {"errors": _validation_errors(error)},
        )
        if trace_failure is not None:
            return trace_failure
        return _error_response(
            400, request_id, "invalid_request", "Request body is invalid."
        )

    @fastapi_app.exception_handler(StarletteHTTPException)
    async def http_error_handler(
        request: Request, error: StarletteHTTPException
    ) -> JSONResponse:
        error_code = "not_found" if error.status_code == 404 else "http_error"
        return _error_response(
            error.status_code, _request_id(request), error_code, "Request failed."
        )

    @fastapi_app.get("/health")
    def health() -> Health:
        return Health(status="ok")

    @fastapi_app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
    def chat_completions(
        chat_request: ChatCompletionRequest, request: Request
    ) -> ChatCompletionResponse:
        extract_response = _submit(request, _extract_request_from_chat(chat_request))
        return _chat_completion(extract_response, model=chat_request.model)

    @fastapi_app.post(
        "/v1/audio/transcriptions", response_model=TranscriptionResponse
    )
    def audio_transcriptions(
        request: Request,
        file: UploadFile = File(...),
        language: str | None = Form(default=None),
        response_format: str | None = Form(default=None),
    ) -> TranscriptionResponse:
        return _transcribe_upload(
            request,
            file,
            language=language or orchestrator_settings.stt_language or None,
            response_format=response_format,
            timeout_s=orchestrator_settings.stt_timeout_s,
        )

    return fastapi_app


def _ensure_timeout_budget(
    app_settings: AppSettings, orchestrator_config: OrchestratorConfig
) -> None:
    """A global budget below the stage budgets makes those timeouts unreachable."""
    budget_s = app_settings.queue_wait_s + worst_case_seconds(
        ExtractRequest(), orchestrator_config
    )
    if budget_s > orchestrator_config.request_timeout_s:
        raise ValueError(
            "REQUEST_TIMEOUT_S must cover the queue wait plus the worst-case"
            f" stage budget ({budget_s:.1f}s), got"
            f" {orchestrator_config.request_timeout_s:.1f}s"
        )


async def _ingress(
    request: Request,
    call_next: RequestResponseEndpoint,
    app_settings: AppSettings,
) -> Response:
    """Trace, size-check, and authenticate before the route runs.

    Returns the error response instead of raising: user middleware sits outside
    Starlette's exception handlers.
    """
    request_id = uuid4()
    request.state.request_id = request_id
    trace_failure = await _record(
        request_id,
        "api.ingress",
        {
            "method": request.method,
            "path": request.url.path,
            "source_ip": request.client.host if request.client else "",
            "user_agent": request.headers.get("user-agent", "")[:300],
        },
    )
    if trace_failure is not None:
        return trace_failure

    if request.url.path == "/health":
        route_response = await call_next(request)
        route_response.headers["X-Request-ID"] = str(request_id)
        return route_response

    body_limit_bytes = (
        app_settings.max_audio_bytes
        if request.url.path in ("/audio/transcriptions", "/v1/audio/transcriptions")
        else app_settings.max_request_bytes
    )
    if _body_too_large(request.headers.get("content-length"), body_limit_bytes):
        trace_failure = await _record(
            request_id, "request.rejected", {"reason": "body_too_large"}
        )
        if trace_failure is not None:
            return trace_failure
        return _error_response(
            413, request_id, "request_too_large", "Request body is too large."
        )

    request_authorized = is_authorized(
        request.headers.get("authorization"), request.app.state.api_keys
    )
    if not request_authorized:
        trace_failure = await _record(
            request_id,
            "api.auth_rejected",
            {"reason": "missing_or_invalid"},
        )
        if trace_failure is not None:
            return trace_failure
        return _error_response(
            401, request_id, "unauthorized", "A valid API key is required."
        )

    trace_failure = await _record(request_id, "api.auth_succeeded", {})
    if trace_failure is not None:
        return trace_failure

    try:
        route_response = await call_next(request)
    except Exception:
        logger.exception("unhandled request error")
        return _error_response(
            500, request_id, "internal_error", "The request failed."
        )
    route_response.headers["X-Request-ID"] = str(request_id)
    return route_response


def _transcribe_upload(
    request: Request,
    audio_upload: UploadFile,
    *,
    language: str | None,
    response_format: str | None,
    timeout_s: float,
) -> TranscriptionResponse:
    if response_format not in (None, "", "json"):
        raise ApiError(
            400, "invalid_request", "Only response_format=json is supported."
        )
    if not stt.is_configured():
        raise ApiError(
            503, "stt_not_configured", "STT endpoint is not configured."
        )
    app_settings: AppSettings = request.app.state.settings
    audio_bytes = audio_upload.file.read(app_settings.max_audio_bytes + 1)
    if not audio_bytes:
        raise ApiError(400, "invalid_request", "Audio file is empty.")
    if len(audio_bytes) > app_settings.max_audio_bytes:
        raise ApiError(413, "request_too_large", "Audio file is too large.")

    file_suffix = Path(audio_upload.filename or "").suffix.lower() or ".mp3"
    with tempfile.TemporaryDirectory(prefix="internet-use-stt-") as temp_directory:
        upload_path = Path(temp_directory) / f"upload{file_suffix}"
        upload_path.write_bytes(audio_bytes)
        transcription = stt.transcribe_audio(
            upload_path,
            timeout_s=timeout_s,
            language_hint=language or None,
        )

    if isinstance(transcription, stt.TranscriptionSuccess):
        return TranscriptionResponse(text=transcription.text)
    if transcription.error_code == "stt_empty_transcript":
        return TranscriptionResponse(text="")
    if transcription.error_code == "stt_not_configured":
        raise ApiError(503, "stt_not_configured", transcription.message)
    error_code = (
        "upstream_stt_failed"
        if transcription.error_code == "stt_request_failed"
        else "upstream_stt_invalid_response"
    )
    raise ApiError(502, error_code, transcription.message)


def _submit(request: Request, extract_request: ExtractRequest) -> ExtractResponse:
    request_queue: RequestQueue = request.app.state.request_queue
    try:
        return request_queue.submit(_request_id(request), extract_request)
    except QueueFullError as error:
        raise ApiError(503, "queue_full", "The request queue is full.") from error
    except QueueExpiredError as error:
        error_message = "The request timed out while waiting."
        raise ApiError(504, "queue_timeout", error_message) from error
    except RequestDeadlineError as error:
        raise ApiError(
            504, "request_timeout", "The request exceeded its time budget."
        ) from error
    except QueueStoppedError as error:
        error_message = "The service is shutting down."
        raise ApiError(503, "service_unavailable", error_message) from error
    except PipelineError as error:
        raise ApiError(error.status_code, error.code, error.message) from error
    except TraceError as error:
        error_message = "Trace storage is unavailable."
        raise ApiError(503, "trace_unavailable", error_message) from error
    except Exception as error:
        logger.exception("pipeline request failed")
        raise ApiError(500, "internal_error", "The request failed.") from error


def _chat_completion(
    extract_response: ExtractResponse, *, model: str | None
) -> ChatCompletionResponse:
    """Wrap an extraction in the OpenAI envelope."""
    return ChatCompletionResponse(
        id=f"chatcmpl-{extract_response.request_id.replace('-', '')}",
        created=int(time.time()),
        model=model or DEFAULT_CHAT_MODEL,
        choices=[
            ChatCompletionChoice(
                message=ChatCompletionMessage(content=_rendered_markdown(extract_response))
            )
        ],
    )


def _rendered_markdown(extract_response: ExtractResponse) -> str:
    """The page Markdown as one document, in fetch order, untruncated.

    Each page is headed by its title and its final URL, so the pieces of a
    multi-page answer stay attributable.
    """
    sections: list[str] = []
    for extracted_page in extract_response.pages:
        if not extracted_page.markdown:
            continue
        page_url = extracted_page.final_url or extracted_page.requested_url
        title = one_line(extracted_page.title) or one_line(page_url) or page_url
        sections.append(
            f"## {title}\n{page_url}\n\n{extracted_page.markdown}"
        )
    return "\n\n".join(sections)


def _extract_request_from_chat(chat_request: ChatCompletionRequest) -> ExtractRequest:
    """Treat a chat message as a URL when it looks like one, else a query.

    A message that is not itself a URL but carries one or more (e.g.
    ``"compare https://a.com and https://b.com"``) is split: every URL becomes
    a direct fetch target and the leftover text becomes the search query. The
    per-request overrides are only passed when the caller set them, so the
    defaults stay owned by ExtractRequest.
    """
    message_text = _chat_text(chat_request)
    message_url = parse_lenient_url(message_text)
    if message_url is not None:
        request_fields: dict[str, Any] = {"url": message_url.geturl()}
    else:
        extracted_urls, remaining_query = extract_urls(message_text)
        if not extracted_urls:
            request_fields = {"query": message_text}
        else:
            request_fields = {"urls": extracted_urls}
            remaining_query = strip_query_filler(remaining_query)
            if remaining_query:
                request_fields["query"] = remaining_query
    if chat_request.max_results is not None:
        request_fields["max_results"] = chat_request.max_results
    if chat_request.max_pages is not None:
        request_fields["max_pages"] = chat_request.max_pages
    return ExtractRequest(**request_fields)


def _chat_text(chat_request: ChatCompletionRequest) -> str:
    """The newest user message that has text, else the newest message of any role."""
    message_texts = [
        (message.role, _message_text(message))
        for message in reversed(chat_request.messages)
    ]
    for prefer_user_role in (True, False):
        for role, message_text in message_texts:
            if message_text and (not prefer_user_role or role == "user"):
                return message_text
    raise ApiError(
        400, "invalid_request", "A message with text content is required."
    )


def _message_text(chat_message: ChatMessage) -> str:
    raw_content = chat_message.content
    if isinstance(raw_content, str):
        return raw_content.strip()
    if isinstance(raw_content, list):
        return "\n".join(
            part.text.strip()
            for part in raw_content
            if part.type == "text" and part.text and part.text.strip()
        ).strip()
    return ""


def _request_id(request: Request) -> UUID:
    state_request_id = getattr(request.state, "request_id", None)
    return state_request_id if isinstance(state_request_id, UUID) else uuid4()


async def _record(
    request_id: UUID, event_type: str, trace_details: Mapping[str, object]
) -> JSONResponse | None:
    """Write one trace event, or return the 503 to send when tracing is down."""
    try:
        await run_in_threadpool(write_event, event_type, request_id, trace_details)
    except TraceError:
        return _trace_unavailable(request_id)
    return None


def _body_too_large(content_length_header: str | None, limit_bytes: int) -> bool:
    """A missing length means streaming; an unreadable one is treated as oversized."""
    if content_length_header is None:
        return False
    try:
        return int(content_length_header) > limit_bytes
    except ValueError:
        logger.debug("unreadable content-length=%r", content_length_header)
        return True


def _validation_errors(error: RequestValidationError) -> list[dict[str, str]]:
    """Where the body failed and why. The submitted values are not recorded."""
    return [
        {
            "field": ".".join(
                str(location_part)
                for location_part in details["loc"]
                if location_part != "body"
            ),
            "reason": str(details["type"]),
            "message": str(details["msg"]),
        }
        for details in list(error.errors())[:MAX_TRACED_VALIDATION_ERRORS]
    ]


def _trace_unavailable(request_id: UUID) -> JSONResponse:
    message = "Trace storage is unavailable."
    return _error_response(503, request_id, "trace_unavailable", message)


_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "invalid_request_error",
    422: "invalid_request_error",
    429: "rate_limit_error",
}


def _error_type(status_code: int) -> str:
    """OpenAI ``error.type`` for a status code."""
    if status_code in _ERROR_TYPES:
        return _ERROR_TYPES[status_code]
    if status_code >= 500:
        return "server_error"
    return "invalid_request_error"


def _error_response(
    status_code: int, request_id: UUID, error_code: str, error_message: str
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "request_id": str(request_id),
            "error": {
                "message": error_message,
                "type": _error_type(status_code),
                "code": error_code,
            },
        },
        headers={"X-Request-ID": str(request_id)},
    )


app = create_app()
