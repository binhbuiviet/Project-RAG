"""Daily sync: re-scrape, compare with the File Search store, upload only the delta.

Run it on its own with:  python -m kb_sync.sync
"""

import logging
from dataclasses import dataclass

from google import genai
from google.genai import errors

from kb_sync.config import Config, load_config
from kb_sync.delta import compute_delta, should_delete_removed
from kb_sync.file_search import (
    StoreState,
    delete_document,
    get_or_create_store,
    make_client,
    read_store_state,
    sha256_file,
    upload_all,
)
from kb_sync.scrape import ScrapedArticle, scrape

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SyncSummary:
    added: int  # new articles uploaded
    updated: int  # changed articles re-uploaded
    skipped: int  # unchanged articles
    removed: int  # articles gone from Zendesk whose documents we deleted
    deleted: int  # documents deleted: old versions, removed articles, extras
    failed: int  # uploads or deletions that failed


def apply_delta(
    client: genai.Client,
    store_name: str,
    scraped: list[ScrapedArticle],
    state: StoreState,
    full_scrape: bool,
) -> SyncSummary:
    """Upload new and changed articles, then delete what the store no longer needs."""
    local_hashes = {item.article.id: sha256_file(item.path) for item in scraped}
    stored_hashes = {article_id: doc.content_hash for article_id, doc in state.documents.items()}
    delta = compute_delta(local_hashes, stored_hashes)

    to_upload = set(delta.added) | set(delta.updated)
    upload = upload_all(client, store_name, [item for item in scraped if item.article.id in to_upload])
    uploaded = set(upload.uploaded_ids)

    # An old version goes only once its new version is in: a failed upload keeps the old one.
    updated = [article_id for article_id in delta.updated if article_id in uploaded]
    to_delete = [state.documents[article_id].name for article_id in updated] + state.extras
    removed = 0
    if should_delete_removed(len(delta.removed), len(state.documents), full_scrape):
        to_delete += [state.documents[article_id].name for article_id in delta.removed]
        removed = len(delta.removed)
    elif delta.removed and full_scrape:
        logger.error("%d of %d articles vanished from Zendesk: too many, deleting none",
                     len(delta.removed), len(state.documents))
    elif delta.removed:
        logger.info("Partial scrape (MAX_ARTICLES): keeping %d articles not fetched this run",
                    len(delta.removed))
    deleted, delete_failed = _delete_documents(client, to_delete)

    summary = SyncSummary(
        added=len(uploaded & set(delta.added)),
        updated=len(updated),
        skipped=len(delta.skipped),
        removed=removed,
        deleted=deleted,
        failed=upload.failed + delete_failed,
    )
    logger.info("Sync done: added=%d updated=%d skipped=%d removed=%d deleted=%d failed=%d",
                summary.added, summary.updated, summary.skipped, summary.removed,
                summary.deleted, summary.failed)
    return summary


def _delete_documents(client: genai.Client, names: list[str]) -> tuple[int, int]:
    """Delete each document; log and count failures instead of stopping. Returns (ok, failed)."""
    deleted = failed = 0
    for name in names:
        try:
            delete_document(client, name)
            deleted += 1
        except errors.APIError as exc:
            failed += 1
            logger.error("Could not delete %s: %s", name, exc)
    return deleted, failed


def sync(cfg: Config) -> SyncSummary:
    """The whole daily job: scrape -> read the store -> delta -> apply."""
    client = make_client(cfg.api_key)  # kept in a variable: the client closes itself when collected
    store_name = get_or_create_store(client, cfg.file_search_store_name)
    scraped = scrape(cfg)
    state = read_store_state(client, store_name)
    return apply_delta(client, store_name, scraped, state, full_scrape=cfg.max_articles is None)


if __name__ == "__main__":
    cfg = load_config()
    logging.basicConfig(
        level=cfg.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    sync(cfg)
