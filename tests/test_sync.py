"""Tests for apply_delta with a fake client: no network, no API key."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import errors

from kb_sync import file_search
from kb_sync.file_search import StoredDocument, StoreState, sha256_file
from kb_sync.scrape import ScrapedArticle
from kb_sync.sync import SyncSummary, apply_delta
from kb_sync.zendesk import Article


@pytest.fixture(autouse=True)
def no_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the real 1 s pause between uploads, so the tests stay fast."""
    monkeypatch.setattr(file_search.time, "sleep", lambda seconds: None)


class FakeClient:
    """Uploads finish at once (files named in fail_uploads raise); deletions are recorded."""

    def __init__(self, fail_uploads: set[str] = frozenset()) -> None:
        self.fail_uploads = fail_uploads
        self.uploaded: list[str] = []
        self.deleted: list[str] = []
        self.file_search_stores = SimpleNamespace(
            upload_to_file_search_store=self._upload,
            documents=SimpleNamespace(delete=self._delete),
        )

    def _upload(self, *, file_search_store_name: str, file: Path, config: dict) -> SimpleNamespace:
        self.uploaded.append(file.name)
        if file.name in self.fail_uploads:
            raise errors.ServerError(503, {"error": {"code": 503, "message": "x", "status": "UNAVAILABLE"}})
        response = SimpleNamespace(document_name=f"docs/new-{file.stem}")
        return SimpleNamespace(done=True, error=None, response=response)

    def _delete(self, *, name: str, config: dict) -> None:
        assert config == {"force": True}
        self.deleted.append(name)


def scraped(tmp_path: Path, ids: range) -> list[ScrapedArticle]:
    items = []
    for article_id in ids:
        path = tmp_path / f"{article_id}.md"
        path.write_text(f"# Article {article_id}\n", encoding="utf-8")
        article = Article(article_id, f"Article {article_id}", f"https://x/{article_id}", "2026-12-20", "")
        items.append(ScrapedArticle(article, path))
    return items


def stored(items: list[ScrapedArticle]) -> dict[int, StoredDocument]:
    """The store as it looks right after uploading exactly these files."""
    return {item.article.id: StoredDocument(f"docs/{item.article.id}", sha256_file(item.path)) for item in items}


def test_second_run_skips_everything(tmp_path: Path) -> None:
    items = scraped(tmp_path, range(1, 6))
    client = FakeClient()
    summary = apply_delta(client, "fileSearchStores/s", items, StoreState(stored(items), []), full_scrape=True)
    assert summary == SyncSummary(added=0, updated=0, skipped=5, removed=0, deleted=0, failed=0)
    assert client.uploaded == [] and client.deleted == []


def test_mixed_run_uploads_the_delta_and_deletes_old_versions(tmp_path: Path) -> None:
    items = scraped(tmp_path, range(1, 11))  # this scrape: articles 1..10
    documents = stored(items[1:])  # the store has 2..10 ...
    documents[2] = StoredDocument("docs/2", "old-hash")  # ... with an older version of 2
    documents[11] = StoredDocument("docs/11", "x")  # ... and 11, gone from Zendesk (1 of 10 = 10%)
    client = FakeClient()

    summary = apply_delta(client, "fileSearchStores/s", items, StoreState(documents, ["docs/dup"]), full_scrape=True)

    assert summary == SyncSummary(added=1, updated=1, skipped=8, removed=1, deleted=3, failed=0)
    assert client.uploaded == ["1.md", "2.md"]
    assert client.deleted == ["docs/2", "docs/dup", "docs/11"]  # old version, extra, removed


def test_failed_upload_keeps_the_old_version(tmp_path: Path) -> None:
    items = scraped(tmp_path, range(1, 3))
    documents = stored(items)
    documents[2] = StoredDocument("docs/2", "old-hash")
    client = FakeClient(fail_uploads={"2.md"})

    summary = apply_delta(client, "fileSearchStores/s", items, StoreState(documents, []), full_scrape=True)

    assert summary == SyncSummary(added=0, updated=0, skipped=1, removed=0, deleted=0, failed=1)
    assert client.deleted == []  # the old version still answers questions; the next run retries


def test_partial_scrape_keeps_articles_it_did_not_fetch(tmp_path: Path) -> None:
    items = scraped(tmp_path, range(1, 31))
    client = FakeClient()
    # MAX_ARTICLES=3: only the first 3 articles were scraped this run.
    summary = apply_delta(client, "fileSearchStores/s", items[:3], StoreState(stored(items), ["docs/dup"]),
                          full_scrape=False)
    assert summary == SyncSummary(added=0, updated=0, skipped=3, removed=0, deleted=1, failed=0)
    assert client.deleted == ["docs/dup"]  # extras are still ours to delete


def test_too_many_vanished_articles_deletes_none_of_them(tmp_path: Path) -> None:
    items = scraped(tmp_path, range(1, 11))
    client = FakeClient()
    # A full scrape that returned only 5 of 10 articles: 50% "removed" looks like a broken scrape.
    summary = apply_delta(client, "fileSearchStores/s", items[:5], StoreState(stored(items), []), full_scrape=True)
    assert summary.removed == 0 and client.deleted == []
