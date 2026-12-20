"""Pure delta logic: which articles to add, update, skip or remove. No network, no files."""

from dataclasses import dataclass

# Above this share of the store, "removed" articles more likely mean a broken scrape than a
# real clean-up on Zendesk (normally 0-2 of ~400 articles disappear per day).
MAX_REMOVED_FRACTION = 0.10


@dataclass(frozen=True)
class Delta:
    added: list[int]  # on Zendesk, not in the store yet
    updated: list[int]  # in the store, but the Markdown changed
    skipped: list[int]  # in the store with the same Markdown
    removed: list[int]  # in the store, no longer on Zendesk


def compute_delta(local_hashes: dict[int, str], stored_hashes: dict[int, str]) -> Delta:
    """Compare article id -> content hash from this scrape with the same map from the store."""
    added: list[int] = []
    updated: list[int] = []
    skipped: list[int] = []
    for article_id, local_hash in sorted(local_hashes.items()):  # sorted: same order every run
        stored_hash = stored_hashes.get(article_id)
        if stored_hash is None:
            added.append(article_id)
        elif stored_hash != local_hash:
            updated.append(article_id)
        else:
            skipped.append(article_id)
    removed = sorted(stored_hashes.keys() - local_hashes.keys())
    return Delta(added, updated, skipped, removed)


def should_delete_removed(
    removed_count: int,
    stored_count: int,
    full_scrape: bool,
    max_fraction: float = MAX_REMOVED_FRACTION,
) -> bool:
    """Delete removed articles only after a full scrape, and only if few of them disappeared.

    A run with MAX_ARTICLES=30 would otherwise "remove" every other article from the store.
    """
    if removed_count == 0 or not full_scrape:
        return False
    return removed_count <= stored_count * max_fraction
