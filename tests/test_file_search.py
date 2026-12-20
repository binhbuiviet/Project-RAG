"""Tests for the File Search helpers with fake clients: no network, no API key."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import errors, types

from kb_sync.file_search import (
    LIST_PAGE_SIZE,
    RETRY_ATTEMPTS,
    StoredDocument,
    StoreNotFoundError,
    UploadError,
    UploadSummary,
    build_metadata,
    count_documents,
    get_or_create_store,
    make_client,
    read_store_state,
    sha256_file,
    upload_all,
    upload_document,
)
from kb_sync.scrape import ScrapedArticle
from kb_sync.zendesk import Article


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


# --- upload_document -------------------------------------------------------------------

ARTICLE = Article(
    id=58353855836307,
    title="How to Use Trash",
    html_url="https://support.optisigns.com/hc/en-us/articles/58353855836307-How-to-Use-Trash",
    updated_at="2026-12-11T18:06:45Z",
    body_html="<p>unused</p>",
)


class FakeUploadClient:
    """Fakes client.file_search_stores.upload_to_file_search_store and client.operations.get.

    The upload returns a not-done operation; each operations.get call returns the next state.
    """

    def __init__(self, states: list[SimpleNamespace]) -> None:
        self.states = states
        self.upload_calls: list[dict] = []
        self.get_calls = 0
        self.file_search_stores = SimpleNamespace(upload_to_file_search_store=self._upload)
        self.operations = SimpleNamespace(get=self._get)

    def _upload(self, *, file_search_store_name: str, file: Path, config: dict) -> SimpleNamespace:
        self.upload_calls.append({"store": file_search_store_name, "file": file, "config": config})
        return SimpleNamespace(done=False, error=None, response=None)

    def _get(self, operation: SimpleNamespace) -> SimpleNamespace:
        self.get_calls += 1
        return self.states.pop(0)


def done(document_name: str = "fileSearchStores/s/documents/doc-1") -> SimpleNamespace:
    return SimpleNamespace(done=True, error=None, response=SimpleNamespace(document_name=document_name))


def test_sha256_file_hashes_the_exact_bytes(tmp_path: Path) -> None:
    path = tmp_path / "a.md"
    path.write_bytes(b"abc")
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_build_metadata_uses_strings_only() -> None:
    metadata = build_metadata(ARTICLE, "hash123")
    assert metadata == [
        {"key": "article_id", "string_value": "58353855836307"},
        {"key": "content_hash", "string_value": "hash123"},
        {"key": "updated_at", "string_value": "2026-12-11T18:06:45Z"},
        {"key": "article_url", "string_value": ARTICLE.html_url},
    ]


def test_upload_sends_config_waits_until_done_and_returns_document_name(tmp_path: Path) -> None:
    path = tmp_path / "58353855836307-How-to-Use-Trash.md"
    path.write_text("# How to Use Trash\n", encoding="utf-8")
    not_done = SimpleNamespace(done=False, error=None, response=None)
    client = FakeUploadClient([not_done, not_done, done()])

    name = upload_document(client, "fileSearchStores/s", path, ARTICLE, poll_seconds=0)

    assert name == "fileSearchStores/s/documents/doc-1"
    assert client.get_calls == 3  # polled until the third state said done
    call = client.upload_calls[0]
    assert call["store"] == "fileSearchStores/s" and call["file"] == path
    config = call["config"]
    assert config["display_name"] == "How to Use Trash"
    assert config["mime_type"] == "text/markdown"
    assert config["chunking_config"]["white_space_config"]["max_tokens_per_chunk"] == 512
    assert {"key": "content_hash", "string_value": sha256_file(path)} in config["custom_metadata"]


def test_upload_error_reported_by_the_operation_is_raised(tmp_path: Path) -> None:
    path = tmp_path / "a.md"
    path.write_text("x", encoding="utf-8")
    failed = SimpleNamespace(done=True, error={"code": 3, "message": "bad file"}, response=None)
    with pytest.raises(UploadError, match="bad file"):
        upload_document(FakeUploadClient([failed]), "fileSearchStores/s", path, ARTICLE, poll_seconds=0)


def test_upload_gives_up_after_the_timeout(tmp_path: Path) -> None:
    path = tmp_path / "a.md"
    path.write_text("x", encoding="utf-8")
    client = FakeUploadClient([])  # never reaches done
    with pytest.raises(TimeoutError):
        upload_document(client, "fileSearchStores/s", path, ARTICLE, poll_seconds=0, timeout_seconds=0)
    assert client.get_calls == 0  # deadline already passed: no polling at all


# --- make_client, count_documents, upload_all --------------------------------------------


def test_client_retries_rate_limits() -> None:
    client = make_client("fake-key")  # creating a client makes no network call
    # Private attribute: there is no public getter. If an SDK upgrade breaks this, re-check.
    assert client._api_client._http_options.retry_options.attempts == RETRY_ATTEMPTS


def test_count_documents_adds_every_state_and_treats_missing_as_zero() -> None:
    store = SimpleNamespace(
        active_documents_count=5, pending_documents_count=None, failed_documents_count=2
    )
    client = SimpleNamespace(file_search_stores=SimpleNamespace(get=lambda *, name: store))
    assert count_documents(client, "fileSearchStores/s") == 7


class FakeBatchClient:
    """Each upload finishes at once (no polling), except files named in `fail`, which raise."""

    def __init__(self, fail: dict[str, Exception]) -> None:
        self.fail = fail
        self.uploaded_files: list[str] = []
        self.file_search_stores = SimpleNamespace(upload_to_file_search_store=self._upload)

    def _upload(self, *, file_search_store_name: str, file: Path, config: dict) -> SimpleNamespace:
        self.uploaded_files.append(file.name)
        if file.name in self.fail:
            raise self.fail[file.name]
        return done(f"{file_search_store_name}/documents/{file.stem}")


def scraped_files(tmp_path: Path, words_per_file: list[int]) -> list[ScrapedArticle]:
    items = []
    for number, words in enumerate(words_per_file, start=1):
        path = tmp_path / f"{number}.md"
        path.write_text("word " * words, encoding="utf-8")
        items.append(ScrapedArticle(ARTICLE, path))
    return items


def test_upload_all_counts_files_and_estimated_chunks(tmp_path: Path) -> None:
    client = FakeBatchClient(fail={})
    summary = upload_all(client, "fileSearchStores/s", scraped_files(tmp_path, [100, 600]), pause_seconds=0)
    # 100 words -> 1 chunk; 600 words -> 2 chunks (512 + the rest, with 50 words of overlap)
    assert summary == UploadSummary(uploaded_ids=[ARTICLE.id, ARTICLE.id], chunks=3, failed=0)
    assert summary.uploaded == 2
    assert client.uploaded_files == ["1.md", "2.md"]


def test_upload_all_skips_a_failed_file_and_keeps_going(tmp_path: Path) -> None:
    client = FakeBatchClient(fail={
        "1.md": api_error(429, "RESOURCE_EXHAUSTED"),  # still rate limited after the SDK retries
        "2.md": UploadError("bad file"),
    })
    summary = upload_all(client, "fileSearchStores/s", scraped_files(tmp_path, [10, 10, 10]), pause_seconds=0)
    assert summary == UploadSummary(uploaded_ids=[ARTICLE.id], chunks=1, failed=2)
    assert client.uploaded_files == ["1.md", "2.md", "3.md"]  # the failures did not stop the loop


# --- read_store_state --------------------------------------------------------------------


def document(name: str, article_id: str | None, content_hash: str = "h", created: str = "2026-12-20T10:00:00Z",
             state: str = "STATE_ACTIVE") -> types.Document:
    """A real SDK Document, shaped like documents.list returns it."""
    metadata = [{"key": "content_hash", "string_value": content_hash}]
    if article_id is not None:
        metadata.append({"key": "article_id", "string_value": article_id})
    return types.Document.model_validate(
        {"name": name, "state": state, "create_time": created, "custom_metadata": metadata}
    )


class FakeDocumentsClient:
    """client.file_search_stores.documents.list returns the given documents (as the pager would)."""

    def __init__(self, docs: list[types.Document]) -> None:
        self.docs = docs
        self.list_calls: list[dict] = []
        self.file_search_stores = SimpleNamespace(documents=SimpleNamespace(list=self._list))

    def _list(self, *, parent: str, config: dict) -> list[types.Document]:
        self.list_calls.append({"parent": parent, "config": config})
        return self.docs


def test_state_maps_article_id_to_document_and_hash() -> None:
    client = FakeDocumentsClient([document("docs/a", "11", "hash-a"), document("docs/b", "22", "hash-b")])
    state = read_store_state(client, "fileSearchStores/s")
    assert state.documents == {11: StoredDocument("docs/a", "hash-a"), 22: StoredDocument("docs/b", "hash-b")}
    assert state.extras == []
    assert client.list_calls == [{"parent": "fileSearchStores/s", "config": {"page_size": LIST_PAGE_SIZE}}]


def test_duplicate_keeps_the_newest_whatever_the_listing_order() -> None:
    old = document("docs/old", "11", "hash-old", created="2026-12-19T10:00:00Z")
    new = document("docs/new", "11", "hash-new", created="2026-12-20T10:00:00Z")
    for listing in ([old, new], [new, old]):
        state = read_store_state(FakeDocumentsClient(listing), "fileSearchStores/s")
        assert state.documents == {11: StoredDocument("docs/new", "hash-new")}
        assert state.extras == ["docs/old"]


def test_failed_document_is_an_extra_and_its_article_counts_as_missing() -> None:
    failed = document("docs/failed", "11", created="2026-12-20T12:00:00Z", state="STATE_FAILED")
    state = read_store_state(FakeDocumentsClient([failed]), "fileSearchStores/s")
    assert state.documents == {}  # so the delta will upload this article again
    assert state.extras == ["docs/failed"]


def test_documents_without_our_metadata_are_left_alone() -> None:
    docs = [document("docs/manual", None), document("docs/odd", "not-a-number")]
    state = read_store_state(FakeDocumentsClient(docs), "fileSearchStores/s")
    assert state.documents == {}
    assert state.extras == []  # never marked for deletion: this job did not create them
