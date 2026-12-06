from pathlib import Path

import pytest

from app.main import AppSettings, create_app
from app.pipeline import ExtractRequest, OrchestratorConfig, worst_case_seconds


def settings(tmp_path: Path, **overrides: object) -> AppSettings:
    values: dict[str, object] = {
        "trace_db_path": tmp_path / "traces.sqlite3",
        "api_keys_file": tmp_path / "api_keys.txt",
        "queue_max_size": 4,
        "queue_wait_s": 10.0,
    }
    values.update(overrides)
    return AppSettings(**values)  # type: ignore[arg-type]


def total_budget(config: OrchestratorConfig, queue_wait_s: float) -> float:
    return queue_wait_s + worst_case_seconds(ExtractRequest(), config)


def test_default_config_global_covers_queue_wait_plus_stage_budgets() -> None:
    config = OrchestratorConfig()

    assert total_budget(config, AppSettings().queue_wait_s) <= config.request_timeout_s


def test_rich_config_global_covers_the_longest_stage_chain() -> None:
    config = OrchestratorConfig(stt_enabled=True, llm_filter_enabled=True)

    assert total_budget(config, AppSettings().queue_wait_s) <= config.request_timeout_s


def test_every_stage_budget_is_below_the_global() -> None:
    config = OrchestratorConfig()

    stage_budgets = {
        "search": config.search_timeout_s * (config.search_retries + 1),
        "fetch": config.fetch_timeout_s * (config.fetch_retries + 1),
        "http": config.http_timeout_s,
        "media": config.media_timeout_s,
        "relevance": config.llm_filter_timeout_s,
        "stt_endpoint": config.stt_timeout_s,
    }
    for stage_name, stage_budget in stage_budgets.items():
        assert stage_budget <= config.request_timeout_s, stage_name


def test_budget_arithmetic_is_pinned() -> None:
    config = OrchestratorConfig(
        search_timeout_s=1.0,
        search_retries=1,
        retry_backoff_s=0.5,
        page_delay_min_s=0.0,
        page_delay_max_s=0.0,
        fetch_timeout_s=2.0,
        fetch_retries=0,
        domain_wait_s=0.1,
        http_timeout_s=0.1,
    )

    # search 1 x (1.0 x 2 + 0.5 backoff) + one page
    # (2.0 fetch + 0.1 http + 3 x 0.1 domain waits).
    assert worst_case_seconds(
        ExtractRequest(max_results=1, max_pages=1), config
    ) == pytest.approx(4.9)


def test_budget_grows_with_more_pages_and_results() -> None:
    config = OrchestratorConfig()

    small = worst_case_seconds(ExtractRequest(max_results=1, max_pages=1), config)
    large = worst_case_seconds(ExtractRequest(max_results=10, max_pages=3), config)

    assert large > small


def test_create_app_rejects_a_global_below_the_stage_budgets(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="REQUEST_TIMEOUT_S"):
        create_app(settings(tmp_path), OrchestratorConfig(request_timeout_s=1.0))


def test_create_app_rejects_a_queue_wait_that_eats_the_global(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="REQUEST_TIMEOUT_S"):
        create_app(settings(tmp_path, queue_wait_s=420.0), OrchestratorConfig())


def test_create_app_accepts_the_default_budget(tmp_path: Path) -> None:
    assert create_app(settings(tmp_path), OrchestratorConfig()) is not None
