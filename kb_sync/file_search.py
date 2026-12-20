"""Gemini File Search (Gemini's managed vector store): client, store lookup, upload.

Run it on its own with:
    python -m kb_sync.file_search                 # show (or create) the store
    python -m kb_sync.file_search --upload-one    # test: upload 1 article, list it, delete it
    python -m kb_sync.file_search --upload-all    # scrape, then upload every article (empty store only)
    python -m kb_sync.file_search --state         # show which articles the store holds
"""

import hashlib
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from google import genai
from google.genai import errors, types

from kb_sync.chunks import chunking_config, estimate_chunks
from kb_sync.config import Config, load_config
from kb_sync.scrape import ScrapedArticle, scrape
from kb_sync.zendesk import Article

logger = logging.getLogger(__name__)

STORE_DISPLAY_NAME = "optibot-kb"  # a label for humans; the store's id is its `name`
POLL_SECONDS = 2  # how often to ask whether indexing has finished
UPLOAD_TIMEOUT_SECONDS = 300  # never wait forever for one document
UPLOAD_PAUSE_SECONDS = 1.0  # be gentle with the rate limit between two uploads
RETRY_ATTEMPTS = 5  # first try + 4 retries
RETRY_INITIAL_DELAY = 5.0  # waits ~5, 10, 20, 40 s: together they outlast a per-minute quota
LIST_PAGE_SIZE = 20  # documents per page when listing: the API maximum (its default is 10)


class StoreNotFoundError(Exception):
    """FILE_SEARCH_STORE_NAME is set, but no such store exists for this API key."""


class UploadError(Exception):
    """Gemini finished processing an upload but reported an error."""


@dataclass(frozen=True)
class UploadSummary:
    uploaded_ids: list[int]  # articles whose upload finished, so callers know which succeeded
    chunks: int  # an estimate: the API does not report how many chunks it made
    failed: int

    @property
    def uploaded(self) -> int:
        return len(self.uploaded_ids)


@dataclass(frozen=True)
class StoredDocument:
    name: str  # e.g. fileSearchStores/<store>/documents/<id>, needed to delete it
    content_hash: str  # SHA-256 of the Markdown we uploaded, compared to spot changes


@dataclass(frozen=True)
class StoreState:
    documents: dict[int, StoredDocument]  # one per article id: the newest usable document
    extras: list[str]  # older duplicates and failed documents: to delete (segment 15)


def make_client(api_key: str) -> genai.Client:
    """A client that retries 429 (rate limit) and 5xx answers with exponential backoff."""
    # Without retry_options the SDK sends every request only once. With them, each HTTP request
    # (start upload, poll, list, delete) is retried on its own, so a retry never re-uploads a file.
    retry = types.HttpRetryOptions(attempts=RETRY_ATTEMPTS, initial_delay=RETRY_INITIAL_DELAY)
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(retry_options=retry))


def get_or_create_store(client: genai.Client, store_name: str | None) -> str:
    """Return the store's resource name, e.g. 'fileSearchStores/abc123'.

    No store_name: create a new store and log its name, to be saved in FILE_SEARCH_STORE_NAME.
    store_name set but missing: fail, instead of silently starting a second, empty store.
    """
    if not store_name:
        store = client.file_search_stores.create(config={"display_name": STORE_DISPLAY_NAME})
        logger.warning(
            "Created a new File Search store. Save it in .env: FILE_SEARCH_STORE_NAME=%s",
            store.name,
        )
        return store.name

    try:
        store = client.file_search_stores.get(name=store_name)
    except errors.ClientError as exc:
        # Gemini answers 403 PERMISSION_DENIED ("...or it may not exist") for a missing store,
        # so it does not reveal which stores exist; 404 is kept in case that changes.
        if exc.code in (403, 404):
            raise StoreNotFoundError(
                f"File Search store {store_name!r} was not found or this API key cannot access it. "
                "Check FILE_SEARCH_STORE_NAME, or leave it empty to create a new store."
            ) from exc
        raise  # other errors (e.g. 400 invalid API key) keep the API's own message

    # The API omits zero-valued fields, so an empty store reports None for its counts.
    logger.info(
        "Using File Search store %s (%s): %d active documents, %d bytes",
        store.name, store.display_name,
        store.active_documents_count or 0, store.size_bytes or 0,
    )
    return store.name


def sha256_file(path: Path) -> str:
    """Hash of the exact bytes we upload, so the hash always matches the stored content."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_metadata(article: Article, content_hash: str) -> list[dict]:
    """custom_metadata for one document. All strings: a 14-digit id is unsafe as a float."""
    values = {
        "article_id": str(article.id),
        "content_hash": content_hash,
        "updated_at": article.updated_at,
        "article_url": article.html_url,  # lets a mid-article chunk be traced to its URL
    }
    return [{"key": key, "string_value": value} for key, value in values.items()]


def upload_document(
    client: genai.Client,
    store_name: str,
    path: Path,
    article: Article,
    poll_seconds: float = POLL_SECONDS,
    timeout_seconds: float = UPLOAD_TIMEOUT_SECONDS,
) -> str:
    """Upload one Markdown file, wait until it is indexed, and return its document name."""
    operation = client.file_search_stores.upload_to_file_search_store(
        file_search_store_name=store_name,
        file=path,
        config={
            "display_name": article.title,
            "mime_type": "text/markdown",
            "chunking_config": chunking_config(),
            "custom_metadata": build_metadata(article, sha256_file(path)),
        },
    )
    # Uploading returns at once; chunking and embedding run in the background (an operation).
    deadline = time.monotonic() + timeout_seconds
    while not operation.done:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Indexing {path.name} took longer than {timeout_seconds}s")
        time.sleep(poll_seconds)
        operation = client.operations.get(operation)

    if operation.error:
        raise UploadError(f"Indexing {path.name} failed: {operation.error}")
    return operation.response.document_name


def count_documents(client: genai.Client, store_name: str) -> int:
    """All documents in the store: active, still indexing, or failed (missing counts are 0)."""
    store = client.file_search_stores.get(name=store_name)
    return sum(
        count or 0
        for count in (store.active_documents_count, store.pending_documents_count,
                      store.failed_documents_count)
    )


def upload_all(
    client: genai.Client,
    store_name: str,
    scraped: list[ScrapedArticle],
    pause_seconds: float = UPLOAD_PAUSE_SECONDS,
) -> UploadSummary:
    """Upload files one at a time. A file that still fails after retries is logged and skipped."""
    uploaded_ids: list[int] = []
    chunks = failed = 0
    for index, item in enumerate(scraped, start=1):
        if index > 1:
            time.sleep(pause_seconds)
        try:
            upload_document(client, store_name, item.path, item.article)
        except (errors.APIError, UploadError, TimeoutError) as exc:
            failed += 1
            logger.error("Upload %d/%d failed for %s: %s", index, len(scraped), item.path.name, exc)
            continue
        uploaded_ids.append(item.article.id)
        chunks += estimate_chunks(item.path.read_text(encoding="utf-8"))
        logger.info("Uploaded %d/%d %s", index, len(scraped), item.path.name)

    logger.info("Uploaded %d files, ~%d chunks (estimate), %d failed", len(uploaded_ids), chunks, failed)
    return UploadSummary(uploaded_ids, chunks, failed)


def delete_document(client: genai.Client, document_name: str) -> None:
    """Delete one document; force=True also deletes its chunks (required once it has any)."""
    client.file_search_stores.documents.delete(name=document_name, config={"force": True})


def read_store_state(client: genai.Client, store_name: str) -> StoreState:
    """List every document (all pages) and map article id -> its newest usable document.

    Duplicates can appear if a run crashes between uploading a new version and deleting the
    old one; failed documents can never be searched. Both go to `extras`. Documents without
    our metadata were not made by this job, so they are only logged, never marked for deletion.
    """
    newest: dict[int, tuple[float, StoredDocument]] = {}  # article id -> (created, document)
    extras: list[str] = []
    foreign = 0
    pager = client.file_search_stores.documents.list(
        parent=store_name, config={"page_size": LIST_PAGE_SIZE}
    )
    for doc in pager:  # the pager fetches the next page by itself
        metadata = {item.key: item.string_value for item in doc.custom_metadata or []}
        article_id, content_hash = metadata.get("article_id") or "", metadata.get("content_hash")
        if not article_id.isdigit() or not content_hash:
            foreign += 1
            logger.warning("Leaving %s alone: it has no article_id/content_hash metadata", doc.name)
            continue
        if doc.state == types.DocumentState.STATE_FAILED:
            extras.append(doc.name)
            continue
        key = int(article_id)
        created = doc.create_time.timestamp() if doc.create_time else 0.0
        candidate = (created, StoredDocument(doc.name, content_hash))
        if key not in newest:
            newest[key] = candidate
            continue
        # A duplicate: keep the newer document, mark the older one for deletion.
        older, newer = sorted([newest[key], candidate], key=lambda pair: pair[0])
        extras.append(older[1].name)
        newest[key] = newer

    documents = {article_id: doc for article_id, (_, doc) in newest.items()}
    logger.info(
        "Store holds %d articles; %d extra documents to delete; %d documents without our metadata",
        len(documents), len(extras), foreign,
    )
    return StoreState(documents, extras)


def _upload_all_command(client: genai.Client, store_name: str, cfg: Config) -> None:
    """Segment 11: fill an empty store. Refuses a non-empty one, which would get duplicates."""
    existing = count_documents(client, store_name)
    if existing:
        sys.exit(
            f"Store {store_name} already has {existing} documents; uploading again would duplicate "
            "them. Leave FILE_SEARCH_STORE_NAME empty to create a new store."
        )
    summary = upload_all(client, store_name, scrape(cfg))
    if summary.failed:
        sys.exit(1)


def _upload_one_demo(client: genai.Client, store_name: str, cfg: Config) -> None:
    """Segment 10 check: upload the newest article, show its listed metadata, then delete it."""
    from kb_sync.files import write_article  # only needed for this demo
    from kb_sync.markdown_convert import html_to_markdown
    from kb_sync.zendesk import fetch_articles

    article = fetch_articles(cfg.zendesk_locale, max_articles=1)[0]
    markdown = html_to_markdown(article.body_html, article.html_url)
    path = write_article(article, markdown, Path(cfg.output_dir))
    logger.info("Uploading %s (~%d chunks)", path.name, estimate_chunks(path.read_text(encoding="utf-8")))
    document_name = upload_document(client, store_name, path, article)
    try:
        for doc in client.file_search_stores.documents.list(parent=store_name):
            if doc.name == document_name:
                metadata = {m.key: m.string_value for m in doc.custom_metadata or []}
                logger.info("Listed %s | %r | state=%s | metadata=%s",
                            doc.name, doc.display_name, doc.state, metadata)
                break
        else:
            logger.warning("Document %s is not listed yet (listing can lag)", document_name)
    finally:  # clean up even if listing fails, so segment 11 does not upload a duplicate
        client.file_search_stores.documents.delete(name=document_name, config={"force": True})
        logger.info("Deleted test document %s", document_name)


if __name__ == "__main__":
    cfg = load_config()
    logging.basicConfig(
        level=cfg.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    client = make_client(cfg.api_key)
    store_name = get_or_create_store(client, cfg.file_search_store_name)
    if "--upload-one" in sys.argv:
        _upload_one_demo(client, store_name, cfg)
    elif "--upload-all" in sys.argv:
        _upload_all_command(client, store_name, cfg)
    elif "--state" in sys.argv:
        state = read_store_state(client, store_name)
        for article_id, doc in list(state.documents.items())[:3]:
            logger.info("Article %d -> %s (hash %s...)", article_id, doc.name, doc.content_hash[:12])
