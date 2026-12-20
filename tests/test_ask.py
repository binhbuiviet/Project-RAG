"""Tests for reading citations out of a generate_content response: no network, no API key.

Responses are built with the SDK's own types, shaped like a real response (segment 12a), so a
misspelled field name fails here instead of in the real call.
"""

from google.genai import types

from ask import Source, extract_sources, format_sources

YOUTUBE_URL = "https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns"


def chunk(title: str, url: str | None) -> dict:
    metadata = [{"key": "article_id", "string_value": "1"}]
    if url:
        metadata.append({"key": "article_url", "string_value": url})
    return {"retrieved_context": {"title": title, "text": "...", "custom_metadata": metadata}}


def response_with(chunks: list[dict] | None) -> types.GenerateContentResponse:
    candidate: dict = {"content": {"role": "model", "parts": [{"text": "answer"}]}}
    if chunks is not None:
        candidate["grounding_metadata"] = {"grounding_chunks": chunks}
    return types.GenerateContentResponse.model_validate({"candidates": [candidate]})


def test_chunks_of_one_article_become_one_source() -> None:
    # The real YouTube answer: 3 chunks, all from the same article.
    title = "How to Use YouTube with OptiSigns"
    response = response_with([chunk(title, YOUTUBE_URL)] * 3)
    assert extract_sources(response) == [Source(title, YOUTUBE_URL)]


def test_keeps_gemini_order_and_stops_at_the_limit() -> None:
    response = response_with([chunk(f"Article {n}", f"https://x/{n}") for n in range(1, 6)])
    assert [s.title for s in extract_sources(response)] == ["Article 1", "Article 2", "Article 3"]


def test_missing_url_metadata_still_gives_the_title() -> None:
    response = response_with([chunk("Old upload", None), chunk("Old upload", None)])
    assert extract_sources(response) == [Source("Old upload", None)]


def test_answer_without_a_search_has_no_sources() -> None:
    assert extract_sources(response_with(None)) == []
    assert extract_sources(types.GenerateContentResponse()) == []  # no candidates at all


def test_format_prints_article_url_lines() -> None:
    text = format_sources([Source("How to Use YouTube with OptiSigns", YOUTUBE_URL), Source("No URL", None)])
    assert text == (
        "Sources:\n"
        "- How to Use YouTube with OptiSigns\n"
        f"  Article URL: {YOUTUBE_URL}\n"
        "- No URL"
    )


def test_format_says_when_there_are_no_sources() -> None:
    assert format_sources([]).startswith("Sources: none")
