# Internet Use

Self-hosted search, scraping, and transcription API. Give it a query or URL; it returns Markdown. OpenAI-compatible chat and transcription endpoints are included.

## Requirements

- Python 3.12, Docker (SearXNG), Chrome, ffmpeg
- A GUI-enabled macOS session for production (Patchright uses headed Chrome)

## Quick start

```bash
make start
```

Installs dependencies, creates `data/api_keys.txt` on first run (printing the bearer key), starts SearXNG, and serves the API at `http://127.0.0.1:8000`.

The first run also asks for two optional OpenAI-compatible services, stored `0600`:

- `data/llm.env` — relevance filter; reconfigure with `make llm-config`.
- `data/stt.env` — media transcription; reconfigure with `make stt-config`.

A blank API key disables that feature. Both fail open.

## API

Every endpoint except `/health` needs `Authorization: Bearer <key>`.

- `POST /v1/chat/completions` — OpenAI chat shape. The last user message is the query or URL; `choices[0].message.content` is the rendered Markdown.
- `POST /v1/audio/transcriptions` — OpenAI-compatible multipart upload; returns `{"text": "..."}`.
- `GET /health` — liveness.

```bash
KEY=replace-with-your-key
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"any","messages":[{"role":"user","content":"how do heat pumps work"}]}'
```

Request fields, response shapes, error codes, and diagnostics: `docs/endpoints.md`.

## Docs

- `docs/endpoints.md` — endpoint reference, error codes, and where per-page diagnostics live.
- `docs/configuration.md` — environment variables and data files.
- `docs/pipeline.md` — how a query or URL is fetched, cleaned, and transcribed.
- `docs/openai-chat-compat.md` — chat compatibility spec and notes.

## Tests

```bash
make test
RUN_LIVE_TESTS=1 .venv/bin/pytest -q tests/test_httpfetch_integration.py
```

The live tests hit X, Reddit, and Hacker News for real; they are skipped unless `RUN_LIVE_TESTS=1`.

## Commands

```bash
make start          # SearXNG + app
make stop           # stop app + SearXNG
make test           # mypy + pytest
make llm-config     # relevance filter endpoint/model/key
make stt-config     # STT endpoint/model/language/key
make browser-profile
```

Production must run in a logged-in GUI session. SearXNG stays in Docker; the app and trace database stay on the host. `make stop` uses `pkill`, so it may also stop other uvicorn processes.
