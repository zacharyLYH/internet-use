# Pipeline

`POST /v1/chat/completions` turns a query or URL into Markdown. The response is the OpenAI envelope only; per-page diagnostics are in the trace database (see `docs/endpoints.md`).

## Query mode

SearXNG -> normalize/dedupe -> drop low-value URLs -> optional LLM relevance filter -> read each page.

The relevance filter uses strict JSON-schema output. If the model rejects the schema (`400/404/422`) or answers with an empty selection, the filter fails open and every result is fetched; the trace records `relevance.failed` with `llm_structured_output_unsupported` or `llm_empty_selection`. That is what keeps query mode from returning no pages.

## URL mode

Read the URL -> clean to Markdown. Pages are visited sequentially with a small randomized delay.

## Transports

- **Plain HTTP first:** every URL that is not a media-only host is read with a curl-equivalent GET through the same cleaner (about a second, no browser). X/Twitter threads, articles, and most server-rendered pages come back this way.
- **Community JSON:** Reddit threads and Hacker News items fall back to their public JSON when the HTML is walled (Reddit `.json`, Hacker News Firebase). No credentials, no third-party mirrors.
- **Media:** media-only hosts (YouTube, TikTok, Instagram, Facebook, Vimeo, Dailymotion, Twitch, SoundCloud, Streamable) go straight to yt-dlp when STT is configured. Text-capable hosts (X/Twitter, Reddit) are transcribed only when the plain HTTP text is thin (under 600 characters) or missing, and that text is kept if transcription fails. yt-dlp skips live streams and media longer than `MAX_MEDIA_DURATION_S` (20 min), prefers existing subtitles, otherwise downloads audio and ffmpeg converts it to 16 kHz mono 64 kbps mp3 before `POST {STT_BASE_URL}/audio/transcriptions`. The provider must accept mp3; wav/flac/ogg also work. The transcript is the page Markdown under `## Transcript`.
- **Browser:** the fallback for anything the cheap transports cannot read (JavaScript pages, bot challenges, blocked HTML). Challenges are recognised and given `CHALLENGE_WAIT_S` to clear.
- **Allowlist (`app/media.py`):** media-only hosts versus media-capable text hosts. The input host is checked, so yt-dlp cannot be used as a generic downloader.

## Traces and logs

Trace events go to `data/traces.sqlite3`; fetched HTML and audio are not stored. `request.started` records the URL or query, and the `http.*`, `media.*`, `fetch.*`, and `extraction.*` events show which transport produced each page. Correlate by `X-Request-ID`.

Each request also writes one log line per stage (`search`, `http`, `fetch`, `clean`, `media`, `stt`, `relevance`) with `duration_ms`, and the orchestrator closes with `request finished request_id=... outcome=... pages=... elapsed_ms=...` (or `request failed request_id=... error=...`).

`counts` in the `request.completed` trace event summarises the pages: `selected` (attempted), `fetched` (a transport answered), `extracted`, `empty`, `failed`, `transcribed`.
