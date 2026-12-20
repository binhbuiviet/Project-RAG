"""Gemini File Search (Gemini's managed vector store): client and store lookup.

Run it on its own with:  python -m kb_sync.file_search
"""

import logging

from google import genai
from google.genai import errors

from kb_sync.config import load_config

logger = logging.getLogger(__name__)

STORE_DISPLAY_NAME = "optibot-kb"  # a label for humans; the store's id is its `name`


class StoreNotFoundError(Exception):
    """FILE_SEARCH_STORE_NAME is set, but no such store exists for this API key."""


def make_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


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


if __name__ == "__main__":
    cfg = load_config()
    logging.basicConfig(
        level=cfg.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    get_or_create_store(make_client(cfg.api_key), cfg.file_search_store_name)
