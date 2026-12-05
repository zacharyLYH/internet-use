"""Process-local concurrency limits for outbound page fetches."""

import threading
from urllib.parse import urlsplit


class DomainMap:
    def __init__(self) -> None:
        self._guard_lock = threading.Lock()
        self._domain_locks: dict[str, threading.Lock] = {}

    def lock_for(self, requested_url: str) -> tuple[str, threading.Lock]:
        hostname = (urlsplit(requested_url).hostname or "").lower().rstrip(".")
        domain = hostname.removeprefix("www.")
        with self._guard_lock:
            return domain, self._domain_locks.setdefault(domain, threading.Lock())


domain_map = DomainMap()
