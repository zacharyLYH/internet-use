import logging
import secrets
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)


class AuthConfigError(RuntimeError):
    """Raised when the API key file cannot provide usable keys."""


def load_api_keys(key_file: Path) -> tuple[bytes, ...]:
    try:
        key_lines = key_file.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise AuthConfigError("API key file is unavailable") from exc

    api_keys = tuple(
        key_line.strip().encode("utf-8")
        for key_line in key_lines
        if key_line.strip() and not key_line.lstrip().startswith("#")
    )
    if not api_keys:
        raise AuthConfigError("API key file contains no usable keys")

    try:
        if key_file.stat().st_mode & 0o077:
            logger.warning("API key file permissions are broader than 0600")
    except OSError:
        logger.debug("could not check API key file permissions", exc_info=True)
    return api_keys


def is_authorized(
    authorization_header: str | None, api_keys: Sequence[bytes]
) -> bool:
    if not authorization_header:
        return False
    scheme, _, bearer_token = authorization_header.partition(" ")
    if scheme.lower() != "bearer" or not bearer_token:
        return False
    presented_key = bearer_token.strip().encode("utf-8")
    if not presented_key:
        return False
    key_matched = False
    for api_key in api_keys:
        key_matched |= secrets.compare_digest(presented_key, api_key)
    return key_matched
