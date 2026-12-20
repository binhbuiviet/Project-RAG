"""Tests for the pure delta logic."""

import pytest

from kb_sync.delta import Delta, compute_delta, should_delete_removed


def test_new_article_is_added() -> None:
    assert compute_delta({1: "a"}, {}) == Delta(added=[1], updated=[], skipped=[], removed=[])


def test_changed_article_is_updated() -> None:
    assert compute_delta({1: "new"}, {1: "old"}) == Delta(added=[], updated=[1], skipped=[], removed=[])


def test_unchanged_article_is_skipped() -> None:
    assert compute_delta({1: "same"}, {1: "same"}) == Delta(added=[], updated=[], skipped=[1], removed=[])


def test_article_gone_from_zendesk_is_removed() -> None:
    assert compute_delta({}, {1: "a"}) == Delta(added=[], updated=[], skipped=[], removed=[1])


def test_mixed_run_sorts_every_list() -> None:
    local = {30: "x", 10: "changed", 20: "same", 40: "new"}
    stored = {20: "same", 10: "old", 30: "x", 99: "gone", 50: "gone too"}
    assert compute_delta(local, stored) == Delta(
        added=[40], updated=[10], skipped=[20, 30], removed=[50, 99]
    )


def test_every_article_is_in_exactly_one_list() -> None:
    local = {n: str(n % 3) for n in range(100)}
    stored = {n: "0" for n in range(50, 150)}
    delta = compute_delta(local, stored)
    in_local = delta.added + delta.updated + delta.skipped
    assert sorted(in_local) == sorted(local)
    assert sorted(in_local + delta.removed) == sorted(local.keys() | stored.keys())


@pytest.mark.parametrize(
    ("removed", "stored", "full_scrape", "expected"),
    [
        (0, 399, True, False),  # nothing to delete
        (2, 399, True, True),  # a normal day
        (10, 100, True, True),  # exactly at the 10% limit
        (11, 100, True, False),  # above it: more likely a broken scrape
        (369, 399, False, False),  # MAX_ARTICLES=30: never delete after a partial scrape
        (1, 399, False, False),  # even one, if the scrape was partial
    ],
)
def test_should_delete_removed(removed: int, stored: int, full_scrape: bool, expected: bool) -> None:
    assert should_delete_removed(removed, stored, full_scrape) is expected
