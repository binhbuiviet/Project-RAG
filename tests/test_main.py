"""Tests for main.py: exit codes and the JSON summary line. sync and load_config are faked."""

import json
import logging

import pytest

import main
from kb_sync.config import Config, ConfigError
from kb_sync.sync import SyncSummary
from kb_sync.zendesk import ZendeskError


def config(store: str | None = "fileSearchStores/s") -> Config:
    return Config(
        api_key="fake-key", file_search_store_name=store, gemini_model=None, max_articles=None,
        output_dir="articles", zendesk_locale="en-us", log_level="INFO",
    )


def run(monkeypatch: pytest.MonkeyPatch, cfg: Config | Exception, result: SyncSummary | Exception) -> int:
    """Run main() with load_config and sync replaced; either may raise instead of returning."""
    def fake_load_config() -> Config:
        if isinstance(cfg, Exception):
            raise cfg
        return cfg

    def fake_sync(_: Config) -> SyncSummary:
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(main, "load_config", fake_load_config)
    monkeypatch.setattr(main, "sync", fake_sync)
    return main.main()


def last_line_json(capsys: pytest.CaptureFixture[str]) -> dict:
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_success_exits_0_and_prints_the_counts(monkeypatch, capsys) -> None:
    summary = SyncSummary(added=0, updated=1, skipped=398, removed=0, deleted=2, failed=0)
    assert run(monkeypatch, config(), summary) == 0
    assert last_line_json(capsys) == {
        "status": "ok", "added": 0, "updated": 1, "skipped": 398, "removed": 0, "deleted": 2, "failed": 0,
    }


def test_one_failed_upload_exits_1(monkeypatch, capsys) -> None:
    summary = SyncSummary(added=0, updated=0, skipped=398, removed=0, deleted=0, failed=1)
    assert run(monkeypatch, config(), summary) == 1
    assert last_line_json(capsys)["status"] == "failed"


def test_missing_store_name_fails_before_syncing(monkeypatch, capsys) -> None:
    never = AssertionError("sync must not run")  # would escape main() and fail the test
    assert run(monkeypatch, config(store=None), never) == 1
    output = last_line_json(capsys)
    assert output["status"] == "error"
    assert output["error"].startswith("ConfigError: FILE_SEARCH_STORE_NAME is not set")


@pytest.mark.parametrize(
    "error",
    [ConfigError("Missing Gemini API key"), ZendeskError("No articles returned")],
)
def test_known_errors_give_one_line_without_traceback(monkeypatch, capsys, caplog, error) -> None:
    if isinstance(error, ConfigError):
        code = run(monkeypatch, error, SyncSummary(0, 0, 0, 0, 0, 0))
    else:
        code = run(monkeypatch, config(), error)
    assert code == 1
    assert last_line_json(capsys)["error"] == f"{type(error).__name__}: {error}"
    errors_logged = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert len(errors_logged) == 1 and errors_logged[0].exc_info is None  # no traceback


def test_unknown_errors_are_not_hidden(monkeypatch) -> None:
    with pytest.raises(RuntimeError):  # a bug: Python prints the traceback and exits 1
        run(monkeypatch, config(), RuntimeError("bug"))


def test_http_request_logs_are_quiet(monkeypatch, capsys) -> None:
    run(monkeypatch, config(), SyncSummary(0, 0, 1, 0, 0, 0))
    assert logging.getLogger("httpx2").level == logging.WARNING
