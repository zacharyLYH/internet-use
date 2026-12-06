import time
from concurrent.futures import Future

import pytest

from app.deadlines import DeadlineController, DeadlineExceeded


def test_expired_budget_rejects_a_stage_before_it_runs() -> None:
    deadlines = DeadlineController(None, time.monotonic() - 1)

    with pytest.raises(DeadlineExceeded) as raised:
        deadlines.run_stage("fetch", 1.0, lambda timeout_s: "never")

    assert raised.value.code == "request_timeout"


def _late_answer(timeout_s: float) -> str:
    time.sleep(0.05)
    return "late"


def test_a_late_stage_answer_survives_while_the_request_has_budget() -> None:
    deadlines = DeadlineController(None, time.monotonic() + 5)

    assert deadlines.run_stage("fetch", 0.01, _late_answer) == "late"


def test_sleep_stops_at_an_expired_budget() -> None:
    deadlines = DeadlineController(None, time.monotonic() - 1)

    with pytest.raises(DeadlineExceeded):
        deadlines.sleep(0.01)


def test_wait_for_raises_when_a_future_never_completes() -> None:
    deadlines = DeadlineController(None, time.monotonic() + 0.05)

    with pytest.raises(DeadlineExceeded) as raised:
        deadlines.wait_for(Future())

    assert raised.value.code == "request_timeout"


def test_wait_for_returns_a_future_that_finished_at_the_deadline() -> None:
    deadlines = DeadlineController(None, time.monotonic() + 0.05)
    finished: Future[str] = Future()
    finished.set_result("done")

    assert deadlines.wait_for(finished) == "done"


def test_a_child_never_outlives_its_parent() -> None:
    parent = DeadlineController(None, time.monotonic() + 1)

    assert parent.child(60).expires_at <= parent.expires_at
