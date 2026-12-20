import pytest
from google.genai import types

from kb_sync.chunks import chunking_config, count_words, estimate_chunks


def words(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


def simulate_chunks(n: int, size: int, overlap: int) -> int:
    """Slide the window word by word, the slow obvious way, to cross-check the formula."""
    if n == 0:
        return 0
    count, start = 0, 0
    while True:
        count += 1
        if start + size >= n:  # this chunk reaches the last word
            return count
        start += size - overlap


def test_count_words_splits_on_any_whitespace() -> None:
    assert count_words("") == 0
    assert count_words("# Title\n\nArticle URL: https://x.y\n- step  one\tdone") == 9


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (0, 0),  # empty text: nothing to chunk
        (1, 1),
        (10, 1),  # exactly one window
        (11, 2),  # one word over: a second chunk starts at word 8
        (18, 2),  # chunks cover words 0-9 and 8-17
        (19, 3),
    ],
)
def test_estimate_small_window_from_the_explanation(n: int, expected: int) -> None:
    assert estimate_chunks(words(n), size=10, overlap=2) == expected


def test_estimate_real_article_size_with_defaults() -> None:
    # The Trash article has 1062 words: 512/50 -> chunks start at 0, 462, 924.
    assert estimate_chunks(words(1062)) == 3


@pytest.mark.parametrize(("size", "overlap"), [(10, 2), (7, 3), (512, 50), (5, 0)])
def test_formula_matches_word_by_word_simulation(size: int, overlap: int) -> None:
    for n in range(0, 3 * size + 5):
        assert estimate_chunks(words(n), size, overlap) == simulate_chunks(n, size, overlap), n


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (10, 10), (10, 12), (10, -1)])
def test_invalid_window_settings_are_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        estimate_chunks("some text", size, overlap)


def test_chunking_config_is_accepted_by_the_sdk_types() -> None:
    config = types.ChunkingConfig.model_validate(chunking_config())  # raises if a key is wrong
    assert config.white_space_config.max_tokens_per_chunk == 512
    assert config.white_space_config.max_overlap_tokens == 50
