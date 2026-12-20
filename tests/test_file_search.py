"""Tests for get_or_create_store with a fake client: no network, no API key."""

from types import SimpleNamespace

import pytest
from google.genai import errors

from kb_sync.file_search import StoreNotFoundError, get_or_create_store


class FakeStores:
    """Stands in for client.file_search_stores and records what was called."""

    def __init__(self, get_error: Exception | None = None) -> None:
        self.get_error = get_error
        self.created_configs: list[dict] = []
        self.got_names: list[str] = []

    def create(self, *, config: dict) -> SimpleNamespace:
        self.created_configs.append(config)
        return SimpleNamespace(name="fileSearchStores/new-123")

    def get(self, *, name: str) -> SimpleNamespace:
        self.got_names.append(name)
        if self.get_error:
            raise self.get_error
        return SimpleNamespace(
            name=name, display_name="optibot-kb", active_documents_count=3, size_bytes=1024
        )


def fake_client(stores: FakeStores) -> SimpleNamespace:
    return SimpleNamespace(file_search_stores=stores)


def api_error(code: int, status: str) -> errors.ClientError:
    return errors.ClientError(code, {"error": {"code": code, "message": "x", "status": status}})


@pytest.mark.parametrize("store_name", [None, ""])
def test_no_store_name_creates_a_new_store(store_name: str | None) -> None:
    stores = FakeStores()
    assert get_or_create_store(fake_client(stores), store_name) == "fileSearchStores/new-123"
    assert stores.created_configs == [{"display_name": "optibot-kb"}]
    assert stores.got_names == []


def test_existing_store_is_reused_without_creating() -> None:
    stores = FakeStores()
    assert get_or_create_store(fake_client(stores), "fileSearchStores/abc") == "fileSearchStores/abc"
    assert stores.got_names == ["fileSearchStores/abc"]
    assert stores.created_configs == []


@pytest.mark.parametrize(
    ("code", "status"),
    [
        (403, "PERMISSION_DENIED"),  # what Gemini really returns for a missing store
        (404, "NOT_FOUND"),
    ],
)
def test_missing_store_fails_instead_of_creating_another(code: int, status: str) -> None:
    stores = FakeStores(get_error=api_error(code, status))
    with pytest.raises(StoreNotFoundError, match="fileSearchStores/gone"):
        get_or_create_store(fake_client(stores), "fileSearchStores/gone")
    assert stores.created_configs == []


def test_other_api_errors_are_not_hidden() -> None:
    stores = FakeStores(get_error=api_error(400, "INVALID_ARGUMENT"))  # e.g. invalid API key
    with pytest.raises(errors.ClientError) as exc_info:
        get_or_create_store(fake_client(stores), "fileSearchStores/abc")
    assert exc_info.value.code == 400
    assert stores.created_configs == []


def test_empty_store_with_missing_counts_is_logged_as_zero(caplog: pytest.LogCaptureFixture) -> None:
    class EmptyStores(FakeStores):
        def get(self, *, name: str) -> SimpleNamespace:
            return SimpleNamespace(
                name=name, display_name="optibot-kb", active_documents_count=None, size_bytes=None
            )

    with caplog.at_level("INFO"):
        get_or_create_store(fake_client(EmptyStores()), "fileSearchStores/abc")
    assert "0 active documents, 0 bytes" in caplog.text
