"""Prompting and env-file helpers shared by the two configure scripts.

Both scripts ask for an OpenAI-compatible endpoint, model, and key, then write a
`0600` env file that `make start` sources.
"""

import getpass
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

TRUE_FLAGS = frozenset({"1", "true", "yes", "on"})


def is_interactive() -> bool:
    """True when a human can answer prompts."""
    return sys.stdin.isatty()


def asked_to_reconfigure(prefix: str) -> bool:
    """True when `<PREFIX>_CONFIGURE` is set to a truthy value."""
    value = os.environ.get(f"{prefix}_CONFIGURE", "")
    return value.strip().lower() in TRUE_FLAGS


def ask(prompt_label: str, default_value: str = "") -> str:
    default_hint = f" [{default_value}]" if default_value else ""
    try:
        typed_answer = input(f"{prompt_label}{default_hint}: ")
    except (EOFError, KeyboardInterrupt):
        print()
        raise SystemExit(1)
    return typed_answer.strip() or default_value


def ask_secret(prompt_label: str) -> str:
    try:
        return getpass.getpass(f"{prompt_label}: ")
    except (EOFError, KeyboardInterrupt):
        print()
        raise SystemExit(1)
    except Exception:
        return ask(prompt_label)


def ask_url(default_url: str, *, prompt_label: str) -> str | None:
    """Ask for an http(s) endpoint, or None after three invalid answers."""
    for _ in range(3):
        typed_value = ask("  Endpoint", default_url).strip()
        if not typed_value:
            return default_url
        parsed_url = urlsplit(typed_value)
        if parsed_url.scheme in ("http", "https") and parsed_url.netloc:
            return typed_value.rstrip("/")
        print(f"  Endpoint must be an http(s) URL, for example {default_url}")
    print(f"{prompt_label}: invalid endpoint, keeping the current behavior.")
    return None


def read_env(env_file: Path) -> dict[str, str]:
    try:
        file_text = env_file.read_text(encoding="utf-8")
    except OSError:
        return {}
    env_values: dict[str, str] = {}
    for raw_line in file_text.splitlines():
        stripped_line = raw_line.strip()
        if not stripped_line or stripped_line.startswith("#") or "=" not in stripped_line:
            continue
        env_key, _, raw_value = stripped_line.partition("=")
        env_values[env_key.strip()] = _unquote(raw_value.strip())
    return env_values


def write_env(
    env_file: Path,
    env_values: dict[str, str],
    *,
    header_lines: tuple[str, ...],
) -> None:
    env_file.parent.mkdir(parents=True, exist_ok=True)
    file_lines = [
        *header_lines,
        *(f"{env_key}={_quote(env_value)}" for env_key, env_value in env_values.items()),
    ]
    env_file.write_text("\n".join(file_lines) + "\n", encoding="utf-8")
    env_file.chmod(0o600)


def _quote(raw_value: str) -> str:
    return "'" + raw_value.replace("'", "'\\''") + "'"


def _unquote(quoted_value: str) -> str:
    if len(quoted_value) >= 2 and quoted_value[0] == quoted_value[-1] == "'":
        return quoted_value[1:-1].replace("'\\''", "'")
    if len(quoted_value) >= 2 and quoted_value[0] == quoted_value[-1] == '"':
        return quoted_value[1:-1]
    return quoted_value
