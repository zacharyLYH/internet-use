"""Optional OpenAI-compatible speech-to-text client.

The endpoint must accept ``POST {base_url}/audio/transcriptions`` as a multipart
upload and answer with ``{"text": "..."}``. Transcription is off unless the
endpoint, model, and key are all present.
"""

import logging
import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx

from app.defaults import STT_TIMEOUT_S
from app.net import shared_client
from app.timing import elapsed_ms

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "whisper-1"
DEFAULT_TIMEOUT_S = STT_TIMEOUT_S


def normalize_base_url(raw_base_url: str) -> str:
    """Collapse duplicate slashes in the path so `host//v1` also works."""
    return re.sub(r"(?<!:)/{2,}", "/", raw_base_url.strip()).rstrip("/")


STT_BASE_URL = normalize_base_url(os.getenv("STT_BASE_URL", DEFAULT_BASE_URL))
STT_API_KEY = os.getenv("STT_API_KEY", "")
STT_MODEL = os.getenv("STT_MODEL", DEFAULT_MODEL)
STT_LANGUAGE = os.getenv("STT_LANGUAGE", "").strip()

TranscriptionErrorCode = Literal[
    "stt_not_configured",
    "stt_request_failed",
    "stt_invalid_response",
    "stt_empty_transcript",
]

CONTENT_TYPES = {
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".wav": "audio/wav",
    ".webm": "audio/webm",
    ".ogg": "audio/ogg",
}

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TranscriptionSuccess:
    text: str


@dataclass(frozen=True, slots=True)
class TranscriptionFailure:
    error_code: TranscriptionErrorCode
    message: str


TranscriptionOutcome = TranscriptionSuccess | TranscriptionFailure


def is_configured() -> bool:
    """True when an endpoint, a model, and an API key are all present."""
    return bool(STT_BASE_URL and STT_MODEL and STT_API_KEY)


def language() -> str | None:
    """Configured language hint, or None to let the endpoint auto-detect."""
    return STT_LANGUAGE or None


def transcribe_audio(
    audio_path: Path,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    language_hint: str | None = None,
) -> TranscriptionOutcome:
    if timeout_s <= 0:
        raise ValueError("timeout_s must be > 0")
    if not is_configured():
        logger.warning("transcription requested without STT credentials")
        return TranscriptionFailure(
            "stt_not_configured", "STT endpoint is not configured."
        )

    started_at = time.monotonic()
    try:
        audio_content_type = CONTENT_TYPES.get(
            audio_path.suffix.lower(), "application/octet-stream"
        )
        with audio_path.open("rb") as audio_file_handle:
            http_response = _get_client().post(
                f"{STT_BASE_URL}/audio/transcriptions",
                headers={"Authorization": f"Bearer {STT_API_KEY}"},
                files={"file": (audio_path.name, audio_file_handle, audio_content_type)},
                data=_form_data(language_hint),
                timeout=timeout_s,
            )
        http_response.raise_for_status()
        transcript_text = _transcript_text(http_response)
    except httpx.HTTPStatusError as exc:
        error_detail = _error_detail(exc.response)
        request_url = f"{STT_BASE_URL}/audio/transcriptions"
        logger.warning(
            "stt request failed url=%s status=%s detail=%s",
            request_url,
            exc.response.status_code,
            error_detail,
        )
        failure_message = (
            f"STT request failed with status {exc.response.status_code}"
            f" for {request_url}."
        )
        if error_detail:
            failure_message = f"{failure_message} {error_detail}"
        return TranscriptionFailure("stt_request_failed", failure_message)
    except httpx.HTTPError as exc:
        logger.warning("stt request error=%s", type(exc).__name__)
        return TranscriptionFailure("stt_request_failed", "STT request failed.")
    except ValueError as exc:
        logger.warning("stt response invalid reason=%s", exc)
        error_code: TranscriptionErrorCode = (
            "stt_empty_transcript"
            if str(exc) == "transcript was empty"
            else "stt_invalid_response"
        )
        return TranscriptionFailure(error_code, str(exc))

    logger.info(
        "stt completed chars=%d duration_ms=%d",
        len(transcript_text),
        elapsed_ms(started_at),
    )
    return TranscriptionSuccess(transcript_text)


def _form_data(language_hint: str | None) -> dict[str, str]:
    form_fields = {"model": STT_MODEL, "response_format": "json"}
    language_value = (language_hint or "").strip()
    if language_value:
        form_fields["language"] = language_value
    return form_fields


def _transcript_text(http_response: httpx.Response) -> str:
    try:
        reply_payload = http_response.json()
    except ValueError as exc:
        raise ValueError("response was not JSON") from exc
    if not isinstance(reply_payload, Mapping):
        raise ValueError("response was not a JSON object")
    transcript_text = reply_payload.get("text")
    if not isinstance(transcript_text, str):
        raise ValueError("response had no text")
    cleaned_transcript = transcript_text.strip()
    if not cleaned_transcript:
        raise ValueError("transcript was empty")
    return cleaned_transcript


def _error_detail(http_response: httpx.Response) -> str:
    try:
        reply_payload = http_response.json()
    except ValueError:
        return ""
    if not isinstance(reply_payload, Mapping):
        return ""
    error_value = reply_payload.get("error")
    if isinstance(error_value, Mapping):
        error_message = error_value.get("message")
        if isinstance(error_message, str):
            return " ".join(error_message.split())[:300]
    if isinstance(error_value, str):
        return " ".join(error_value.split())[:300]
    return ""


def _get_client() -> httpx.Client:
    return shared_client("stt", timeout_s=DEFAULT_TIMEOUT_S)
