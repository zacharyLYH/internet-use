from collections.abc import Iterator
from pathlib import Path

import pytest

from app.tracer import close_tracer, init_tracer
from tests.test_utils import remove_sqlite_database, running_site


@pytest.fixture(scope="session")
def site() -> Iterator[str]:
    with running_site() as url:
        yield url


@pytest.fixture
def trace_db(tmp_path: Path) -> Iterator[Path]:
    close_tracer()
    path = tmp_path / "traces.sqlite3"
    init_tracer(path)
    try:
        yield path
    finally:
        close_tracer()
        remove_sqlite_database(path)
