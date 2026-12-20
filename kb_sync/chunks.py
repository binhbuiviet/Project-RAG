"""Chunking settings for Gemini File Search, plus an offline estimate of the chunk count.

Gemini's white_space_config counts whitespace-separated words (at most 512 per chunk, per the
API reference), so we count words the same way. The API does not report how many chunks it
made, so the number we log is an estimate.
"""

import math

CHUNK_WORDS = 512  # the API maximum; keeps ~83% of heading sections whole (256 keeps ~62%)
OVERLAP_WORDS = 50  # longer than ~99% of list steps (~51 words), costs only ~5% more chunks


def count_words(text: str) -> int:
    return len(text.split())


def estimate_chunks(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> int:
    """How many chunks a window of `size` words, sharing `overlap` words, makes from text."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError(f"Need size > 0 and 0 <= overlap < size, got {size=}, {overlap=}")
    words = count_words(text)
    if words == 0:
        return 0
    if words <= size:
        return 1
    step = size - overlap  # each new chunk starts this many words after the previous one
    return 1 + math.ceil((words - size) / step)


def chunking_config(size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> dict:
    """The `chunking_config` value for upload_to_file_search_store."""
    return {"white_space_config": {"max_tokens_per_chunk": size, "max_overlap_tokens": overlap}}
