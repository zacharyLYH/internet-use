# Configuration

Settings are environment variables. `make start` sources `data/llm.env` and `data/stt.env` after the shell environment.

## Data files

| Path | Purpose |
| --- | --- |
| `data/api_keys.txt` | Bearer keys, one per line; `#` comments allowed. Created by `make start` / `make api-key`. |
| `data/llm.env` | Optional relevance filter settings. Created by `make llm-config`. |
| `data/stt.env` | Optional media transcription settings. Created by `make stt-config`. |
| `data/traces.sqlite3` | Trace events. Fetched HTML and audio are not stored. |

## Variables

| Variable | Default |
| --- | --- |
| `SEARXNG_URL` | `http://localhost:49731` |
| `TRACE_DB_PATH` | `data/traces.sqlite3` |
| `API_KEYS_FILE` | `data/api_keys.txt` |
| `QUEUE_MAX_SIZE` / `QUEUE_WAIT_S` | `100` / `30` |
| `MAX_REQUEST_BYTES` | `1000000` |
| `MAX_AUDIO_BYTES` | `25000000` |
| `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` | `https://api.openai.com/v1` / `gpt-4o-mini` / unset |
| `LLM_FILTER_TIMEOUT_S` | `10` |
| `STT_BASE_URL` / `STT_MODEL` / `STT_API_KEY` | `https://api.openai.com/v1` / `whisper-1` / unset |
| `STT_LANGUAGE` | unset (auto-detect) |
| `STT_TIMEOUT_S` / `MEDIA_TIMEOUT_S` | `300` / `120` |
| `MAX_MEDIA_DURATION_S` | `1200` |
| `MAX_TRANSCRIPT_CHARS` | `40000` |
| `HTTP_TIMEOUT_S` | `10` |
| `HTTP_TEXT_ENABLED` | `1` (set `0` to skip plain HTTP) |
| `CHALLENGE_WAIT_S` | `5` |

`LLM_MODEL` should support `response_format` with a strict `json_schema` and honour it. If it rejects the schema or returns an empty selection, the relevance filter fails open and all search results are fetched; the trace records the failure.

`STT_*` is used both by `/v1/audio/transcriptions` and by the media pipeline for video/audio pages.
