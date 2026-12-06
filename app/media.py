"""Download and transcribe audio from allowlisted media hosts.

Only mainstream video/audio platforms are eligible, so yt-dlp cannot be used as
a generic downloader or SSRF tool. Preference order: existing subtitles, then
the user's STT endpoint, then the description alone.
"""

import html
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError

from app import stt
from app.deadlines import DeadlineController, DeadlineExceeded
from app.defaults import MEDIA_MAX_DURATION_S, MEDIA_TIMEOUT_S
from app.text import one_line, strip_text
from app.timing import elapsed_ms
from app.urls import host_matches, parse_http_url

MEDIA_DOMAINS = frozenset(
    {
        "youtube.com",
        "youtu.be",
        "youtube-nocookie.com",
        "tiktok.com",
        "instagram.com",
        "facebook.com",
        "fb.watch",
        "vimeo.com",
        "dailymotion.com",
        "dai.ly",
        "twitch.tv",
        "soundcloud.com",
        "streamable.com",
    }
)

# Text-first hosts that also publish audio/video, so yt-dlp stays an option
# after the text attempt.
MEDIA_CAPABLE_TEXT_DOMAINS = frozenset(
    {"x.com", "twitter.com", "reddit.com", "redd.it"}
)

PREFERRED_SUBTITLE_LANGUAGES = ("en", "en-US", "en-GB")
SUBTITLE_FORMATS = ("json3", "vtt", "srt", "srv3", "ttml")
MAX_TRANSCRIPT_CHARS = int(os.getenv("MAX_TRANSCRIPT_CHARS", "40000"))
DEFAULT_MAX_DURATION_S = MEDIA_MAX_DURATION_S
DEFAULT_TIMEOUT_S = MEDIA_TIMEOUT_S

TranscriptSource = Literal["subtitles", "stt", "none"]
TranscriptState = Literal["extracted", "unavailable", "skipped", "failed"]

VTT_TAG = re.compile(r"<[^>]+>")
VTT_TIMESTAMP = re.compile(r"^\d{2}:\d{2}:\d{2}[.,]\d{3}\s*-->")
VTT_CUE_NUMBER = re.compile(r"^\d+$")
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")

logger = logging.getLogger(__name__)


class MediaError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class MediaMetadata:
    requested_url: str
    final_url: str
    title: str
    description: str
    duration_s: int | None
    uploader: str | None
    platform: str | None


@dataclass(frozen=True, slots=True)
class MediaSuccess:
    metadata: MediaMetadata
    transcript: str
    transcript_source: TranscriptSource
    transcript_state: TranscriptState
    error_code: str | None = None
    error_message: str | None = None


@dataclass(frozen=True, slots=True)
class MediaFailure:
    requested_url: str
    error_code: str
    error_message: str


MediaOutcome = MediaSuccess | MediaFailure


def is_media_url(url: str) -> bool:
    """True when the URL belongs to an allowlisted media-only platform."""
    parsed_url = parse_http_url(url)
    if parsed_url is None or parsed_url.hostname is None:
        return False
    return host_matches(parsed_url.hostname, MEDIA_DOMAINS)


def is_transcribable_url(url: str) -> bool:
    """True when transcription is a sensible transport for this URL."""
    parsed_url = parse_http_url(url)
    if parsed_url is None or parsed_url.hostname is None:
        return False
    hostname = parsed_url.hostname
    return host_matches(hostname, MEDIA_DOMAINS) or host_matches(
        hostname, MEDIA_CAPABLE_TEXT_DOMAINS
    )


def transcribe_media(
    requested_url: str,
    *,
    max_duration_s: int = DEFAULT_MAX_DURATION_S,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    language_hint: str | None = None,
    deadlines: DeadlineController | None = None,
) -> MediaOutcome:
    if max_duration_s < 1:
        raise ValueError("max_duration_s must be >= 1")
    if timeout_s <= 0:
        raise ValueError("timeout_s must be > 0")

    started_at = time.monotonic()
    request_deadlines = deadlines or DeadlineController(None, started_at + timeout_s)
    try:
        media_info = request_deadlines.run_stage(
            "media_probe", timeout_s, lambda timeout: _probe(requested_url, timeout)
        )
    except MediaError as exc:
        logger.info("media metadata failed url=%s code=%s", requested_url, exc.code)
        return MediaFailure(requested_url, exc.code, exc.message)
    except DeadlineExceeded as exc:
        return MediaFailure(requested_url, "media_timeout", str(exc))

    metadata = _metadata(requested_url, media_info)
    skip_reason = _skip_reason(media_info, metadata, max_duration_s)
    if skip_reason is not None:
        return _metadata_only(metadata, "skipped", *skip_reason)

    try:
        transcript_text = request_deadlines.run_stage(
            "media_subtitles",
            request_deadlines.remaining(),
            lambda timeout: _fetch_subtitle_text(media_info, language_hint, timeout),
        )
    except MediaError as exc:
        return _metadata_only(metadata, "failed", exc.code, exc.message)
    except DeadlineExceeded as exc:
        return _metadata_only(metadata, "failed", "media_timeout", str(exc))
    transcript_source: TranscriptSource = "subtitles"
    if not transcript_text:
        transcript_source = "stt"
        try:
            transcript_text = _stt_text(
                requested_url, timeout_s, language_hint, request_deadlines
            )
        except MediaError as exc:
            return _metadata_only(
                metadata, _state_for(exc.code), exc.code, exc.message
            )
        except DeadlineExceeded as exc:
            return _metadata_only(metadata, "failed", "media_timeout", str(exc))

    clipped_transcript = _clip(transcript_text)
    logger.info(
        "media transcribed url=%s source=%s chars=%d duration_ms=%d",
        requested_url,
        transcript_source,
        len(clipped_transcript),
        elapsed_ms(started_at),
    )
    return MediaSuccess(
        metadata=metadata,
        transcript=clipped_transcript,
        transcript_source=transcript_source,
        transcript_state="extracted",
    )


def _skip_reason(
    media_info: dict[str, Any], metadata: MediaMetadata, max_duration_s: int
) -> tuple[str, str] | None:
    if bool(media_info.get("is_live")):
        return "media_live_unsupported", "Live streams are not transcribed."
    if metadata.duration_s is not None and metadata.duration_s > max_duration_s:
        return "media_too_long", f"Media is longer than {max_duration_s} seconds."
    return None


def _state_for(error_code: str) -> TranscriptState:
    if error_code == "stt_not_configured":
        return "skipped"
    if error_code == "stt_empty_transcript":
        return "unavailable"
    return "failed"


def _stt_text(
    requested_url: str,
    timeout_s: float,
    language_hint: str | None,
    deadlines: DeadlineController,
) -> str:
    """Download, normalise, and transcribe the audio. Raises MediaError."""
    if not stt.is_configured():
        raise MediaError("stt_not_configured", "STT endpoint is not configured.")
    with tempfile.TemporaryDirectory(prefix="internet-use-media-") as temp_directory:
        work_directory = Path(temp_directory)
        downloaded_audio = deadlines.run_stage(
            "media_download",
            timeout_s,
            lambda timeout: _download_audio(requested_url, work_directory, timeout),
        )
        normalized_audio = deadlines.run_stage(
            "media_normalize",
            timeout_s,
            lambda timeout: _normalize_audio(downloaded_audio, work_directory, timeout),
        )
        transcription = deadlines.run_stage(
            "stt",
            timeout_s,
            lambda timeout: stt.transcribe_audio(
                normalized_audio, timeout_s=timeout, language_hint=language_hint
            ),
        )
    if isinstance(transcription, stt.TranscriptionFailure):
        raise MediaError(transcription.error_code, transcription.message)
    return transcription.text


def _metadata_only(
    metadata: MediaMetadata,
    transcript_state: TranscriptState,
    error_code: str,
    error_message: str,
) -> MediaSuccess:
    return MediaSuccess(
        metadata=metadata,
        transcript="",
        transcript_source="none",
        transcript_state=transcript_state,
        error_code=error_code,
        error_message=error_message,
    )


def _metadata(requested_url: str, media_info: dict[str, Any]) -> MediaMetadata:
    raw_duration = media_info.get("duration")
    duration_s = int(raw_duration) if isinstance(raw_duration, (int, float)) else None
    return MediaMetadata(
        requested_url=requested_url,
        final_url=strip_text(media_info.get("webpage_url")) or requested_url,
        title=one_line(media_info.get("title")),
        description=strip_text(media_info.get("description")),
        duration_s=duration_s,
        uploader=one_line(media_info.get("uploader")) or one_line(media_info.get("channel")),
        platform=one_line(media_info.get("extractor_key")) or _host(requested_url),
    )


def _probe(requested_url: str, timeout_s: float) -> dict[str, Any]:
    probe_options: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "socket_timeout": timeout_s,
        "retries": 0,
        "extractor_retries": 0,
        "cachedir": False,
        "logger": _QuietLogger(),
    }
    try:
        with YoutubeDL(cast(Any, probe_options)) as downloader:
            media_info = downloader.extract_info(requested_url, download=False)
    except DownloadError as exc:
        raise MediaError("media_unavailable", _clean_error(exc)) from exc
    except Exception as exc:
        raise MediaError(
            "media_unavailable", f"Media lookup failed ({type(exc).__name__})."
        ) from exc
    if not isinstance(media_info, dict):
        raise MediaError("media_unavailable", "Media metadata was not available.")
    return cast(dict[str, Any], media_info)


def _download_audio(requested_url: str, target_directory: Path, timeout_s: float) -> Path:
    download_options: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "format": "bestaudio/best",
        "outtmpl": str(target_directory / "audio.%(ext)s"),
        "socket_timeout": timeout_s,
        "retries": 0,
        "extractor_retries": 0,
        "fragment_retries": 0,
        "cachedir": False,
        "logger": _QuietLogger(),
    }
    try:
        with YoutubeDL(cast(Any, download_options)) as downloader:
            downloader.download([requested_url])
    except DownloadError as exc:
        raise MediaError("media_download_failed", _clean_error(exc)) from exc
    except Exception as exc:
        raise MediaError(
            "media_download_failed",
            f"Audio download failed ({type(exc).__name__}).",
        ) from exc
    for audio_file in sorted(target_directory.glob("audio.*")):
        if audio_file.suffix == ".part" or not audio_file.is_file():
            continue
        if audio_file.stat().st_size > 0:
            return audio_file
    raise MediaError("media_download_failed", "Audio download produced no file.")


def _normalize_audio(downloaded_audio: Path, target_directory: Path, timeout_s: float) -> Path:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise MediaError(
            "ffmpeg_missing", "ffmpeg is required for media transcription."
        )
    output_path = target_directory / "upload.mp3"
    ffmpeg_command = [
        ffmpeg_path,
        "-nostdin",
        "-y",
        "-i",
        str(downloaded_audio),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "64k",
        str(output_path),
    ]
    try:
        conversion = subprocess.run(
            ffmpeg_command, capture_output=True, timeout=timeout_s, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise MediaError(
            "ffmpeg_failed", f"Audio conversion failed ({type(exc).__name__})."
        ) from exc
    if conversion.returncode != 0 or not output_path.exists():
        stderr_lines = conversion.stderr.decode("utf-8", "replace").strip().splitlines()
        failure_message = (
            stderr_lines[-1][:300] if stderr_lines else "Audio conversion failed."
        )
        raise MediaError("ffmpeg_failed", failure_message)
    return output_path


def _fetch_subtitle_text(
    media_info: dict[str, Any], language_hint: str | None, timeout_s: float
) -> str:
    subtitle_track = _subtitle_track(media_info, language_hint)
    if subtitle_track is None:
        return ""
    track_url, track_format = subtitle_track
    download_options: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": timeout_s,
        "logger": _QuietLogger(),
    }
    try:
        with YoutubeDL(cast(Any, download_options)) as downloader:
            subtitle_bytes = downloader.urlopen(track_url).read()
    except Exception as exc:
        logger.warning("subtitle download failed error=%s", type(exc).__name__)
        return ""
    if not isinstance(subtitle_bytes, bytes):
        return ""
    subtitle_text = subtitle_bytes.decode("utf-8", "replace")
    if track_format == "json3":
        return _parse_json3(subtitle_text)
    return _parse_vtt(subtitle_text)


def _subtitle_track(
    media_info: dict[str, Any], language_hint: str | None
) -> tuple[str, str] | None:
    caption_buckets = [
        bucket
        for bucket in (media_info.get("subtitles"), media_info.get("automatic_captions"))
        if isinstance(bucket, dict)
    ]
    if not caption_buckets:
        return None
    languages: set[str] = set()
    for bucket in caption_buckets:
        languages.update(
            language_code
            for language_code in bucket
            if isinstance(language_code, str)
        )
    for language in _language_order(languages, language_hint):
        for bucket in caption_buckets:
            subtitle_track = _track_for(bucket.get(language))
            if subtitle_track is not None:
                return subtitle_track
    return None


def _track_for(format_entries: object) -> tuple[str, str] | None:
    if not isinstance(format_entries, list):
        return None
    url_by_format: dict[str, str] = {}
    for format_entry in format_entries:
        if not isinstance(format_entry, dict):
            continue
        format_name = format_entry.get("ext")
        track_url = format_entry.get("url")
        if isinstance(format_name, str) and isinstance(track_url, str):
            url_by_format.setdefault(format_name, track_url)
    for format_name in SUBTITLE_FORMATS:
        track_url = url_by_format.get(format_name)
        if track_url:
            return track_url, format_name
    return None


def _language_order(
    languages: set[str], language_hint: str | None
) -> list[str]:
    preferred_languages: list[str] = []
    if language_hint:
        preferred_languages.append(language_hint)
    preferred_languages.extend(PREFERRED_SUBTITLE_LANGUAGES)
    ordered_languages = [
        language_code
        for language_code in preferred_languages
        if language_code in languages
    ]
    ordered_languages.extend(
        sorted(
            language_code
            for language_code in languages
            if language_code not in ordered_languages
        )
    )
    return ordered_languages


def _parse_vtt(subtitle_text: str) -> str:
    caption_lines: list[str] = []
    for raw_line in subtitle_text.splitlines():
        caption_line = raw_line.strip()
        if not caption_line or caption_line.startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue
        if VTT_TIMESTAMP.match(caption_line) or VTT_CUE_NUMBER.match(caption_line):
            continue
        caption_text = html.unescape(VTT_TAG.sub("", caption_line)).strip()
        if caption_text:
            caption_lines.append(caption_text)
    return _join_caption_lines(caption_lines)


def _parse_json3(subtitle_text: str) -> str:
    try:
        transcript_json = json.loads(subtitle_text)
    except ValueError:
        return ""
    if not isinstance(transcript_json, dict):
        return ""
    caption_events = transcript_json.get("events")
    if not isinstance(caption_events, list):
        return ""
    caption_lines: list[str] = []
    for caption_event in caption_events:
        if not isinstance(caption_event, dict):
            continue
        segments = caption_event.get("segs")
        if not isinstance(segments, list):
            continue
        caption_piece = "".join(
            segment.get("utf8", "")
            for segment in segments
            if isinstance(segment, dict) and isinstance(segment.get("utf8"), str)
        )
        caption_piece = " ".join(caption_piece.split())
        if caption_piece:
            caption_lines.append(caption_piece)
    return _join_caption_lines(caption_lines)


def _join_caption_lines(caption_lines: list[str]) -> str:
    deduped_lines: list[str] = []
    for caption_line in caption_lines:
        if deduped_lines and deduped_lines[-1] == caption_line:
            continue
        deduped_lines.append(caption_line)
    return " ".join(deduped_lines).strip()


def _clip(transcript_text: str) -> str:
    single_line = one_line(transcript_text)
    if len(single_line) <= MAX_TRANSCRIPT_CHARS:
        return single_line
    clipped_text = single_line[:MAX_TRANSCRIPT_CHARS]
    last_space = clipped_text.rfind(" ")
    if last_space > 0:
        clipped_text = clipped_text[:last_space]
    return clipped_text.rstrip() + "..."


def _clean_error(download_error: BaseException) -> str:
    failure_message = ANSI_ESCAPE.sub("", str(download_error)).strip()
    failure_message = failure_message.removeprefix("ERROR: ").strip()
    return failure_message[:300] or "Media extraction failed."


def _host(requested_url: str) -> str | None:
    parsed_url = parse_http_url(requested_url)
    return parsed_url.hostname if parsed_url is not None else None


class _QuietLogger:
    def debug(self, _message: str) -> None:
        pass

    def info(self, _message: str) -> None:
        pass

    def warning(self, _message: str) -> None:
        pass

    def error(self, message: str) -> None:
        logger.debug("yt-dlp: %s", message)

