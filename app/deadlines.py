"""One owner for request budgets and stage timeout handling."""

import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, TimeoutError
from contextlib import contextmanager
from typing import NoReturn, TypeVar
from uuid import UUID

from app.tracer import trace_event, write_events

T = TypeVar("T")


class DeadlineExceeded(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class DeadlineController:
    def __init__(self, request_id: UUID | None, expires_at: float) -> None:
        self.request_id = request_id
        self.expires_at = expires_at

    def child(self, child_limit_s: float) -> "DeadlineController":
        return DeadlineController(
            self.request_id, min(self.expires_at, time.monotonic() + child_limit_s)
        )

    def remaining(self) -> float:
        return max(0.0, self.expires_at - time.monotonic())

    def check(self, stage_name: str = "request") -> None:
        if self.remaining() == 0:
            self._expired(stage_name)

    def wait_for(self, pending_future: Future[T]) -> T:
        try:
            return pending_future.result(timeout=self.remaining())
        except TimeoutError:
            if pending_future.done():
                # Finished as the budget ran out: surface the real outcome.
                return pending_future.result()
            self._expired("request")

    def run_stage(
        self, stage_name: str, stage_limit_s: float, stage_operation: Callable[[float], T]
    ) -> T:
        stage_deadline = min(self.expires_at, time.monotonic() + stage_limit_s)
        stage_timeout_s = max(0.0, stage_deadline - time.monotonic())
        if stage_timeout_s <= 0:
            self._expired(stage_name)
        try:
            stage_result = stage_operation(stage_timeout_s)
        except Exception:
            if time.monotonic() >= self.expires_at:
                self._expired(stage_name)
            raise
        # A stage that answered after its own limit still answered; only the
        # request budget, not the stage budget, can void a finished result.
        if time.monotonic() >= self.expires_at:
            self._expired(stage_name)
        return stage_result

    def sleep(self, pause_s: float) -> None:
        self.check()
        time.sleep(min(pause_s, self.remaining()))
        self.check()

    @contextmanager
    def domain_permit(
        self,
        domain: str,
        domain_lock: threading.Lock,
        *,
        wait_s: float | None = None,
    ) -> Iterator[None]:
        started_at = time.monotonic()
        self._trace("domain.wait", domain=domain)
        acquire_timeout_s = self.remaining()
        if wait_s is not None:
            acquire_timeout_s = min(acquire_timeout_s, wait_s)
        if not domain_lock.acquire(timeout=acquire_timeout_s):
            self._trace(
                "domain.timeout",
                domain=domain,
                waited_ms=int((time.monotonic() - started_at) * 1000),
            )
            self._expired("domain_wait", "domain_wait")
        try:
            self._trace(
                "domain.acquired",
                domain=domain,
                waited_ms=int((time.monotonic() - started_at) * 1000),
            )
            yield
        finally:
            domain_lock.release()
            self._trace("domain.released", domain=domain)

    def _expired(
        self, stage_name: str, error_code: str = "request_timeout"
    ) -> NoReturn:
        self._trace("stage.timeout", stage=stage_name, error_code=error_code)
        raise DeadlineExceeded(error_code)

    def _trace(self, event_type: str, **event_details: object) -> None:
        if self.request_id is not None:
            write_events(self.request_id, (trace_event(event_type, **event_details),))
