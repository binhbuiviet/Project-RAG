"""Ask OptiBot one question, answered from the Gemini File Search store.

Usage:  python ask.py "How do I add a YouTube video?"
"""

import sys
from dataclasses import dataclass

from google import genai
from google.genai import types

from kb_sync.config import load_config
from kb_sync.file_search import make_client

# Pasted verbatim from the brief.
SYSTEM_PROMPT = """You are OptiBot, the customer-support bot for OptiSigns.com.
• Tone: helpful, factual, concise.
• Only answer using the uploaded docs.
• Max 5 bullet points; else link to the doc.
• Cite up to 3 "Article URL:" lines per reply."""
MAX_SOURCES = 3  # the prompt allows up to 3 "Article URL:" lines


@dataclass(frozen=True)
class Source:
    title: str
    url: str | None  # None if the API did not return our article_url metadata


def ask(client: genai.Client, model: str, store_name: str, question: str) -> types.GenerateContentResponse:
    """One generate_content call that lets the model search our File Search store."""
    return client.models.generate_content(
        model=model,
        contents=question,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[types.Tool(file_search=types.FileSearch(file_search_store_names=[store_name]))],
        ),
    )


def extract_sources(response: types.GenerateContentResponse, limit: int = MAX_SOURCES) -> list[Source]:
    """Articles the answer was grounded on, in the order Gemini listed them, without duplicates.

    Several chunks often come from one article, so they are merged by URL. The URL comes from
    the custom_metadata we set at upload time, which every chunk carries, even mid-article ones.
    """
    if not response.candidates or response.candidates[0].grounding_metadata is None:
        return []  # the model answered without searching the store
    sources: list[Source] = []
    seen: set[str] = set()
    for chunk in response.candidates[0].grounding_metadata.grounding_chunks or []:
        context = chunk.retrieved_context
        if context is None:
            continue
        metadata = {item.key: item.string_value for item in context.custom_metadata or []}
        url = metadata.get("article_url")
        key = url or context.title or ""
        if key in seen:
            continue
        seen.add(key)
        sources.append(Source(context.title or "(untitled)", url))
        if len(sources) == limit:
            break
    return sources


def format_sources(sources: list[Source]) -> str:
    """Print sources as the brief's "Article URL:" lines, whatever link style the model used."""
    if not sources:
        return "Sources: none (the answer did not come from the uploaded docs)"
    lines = ["Sources:"]
    for source in sources:
        lines.append(f"- {source.title}")
        if source.url:
            lines.append(f"  Article URL: {source.url}")
    return "\n".join(lines)


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        sys.exit('Usage: python ask.py "How do I add a YouTube video?"')
    cfg = load_config()
    if not cfg.gemini_model:
        sys.exit("Set GEMINI_MODEL, e.g. gemini-3.5-flash-lite")
    if not cfg.file_search_store_name:
        sys.exit("Set FILE_SEARCH_STORE_NAME to the store filled by kb_sync.file_search --upload-all")

    client = make_client(cfg.api_key)  # kept in a variable: the client closes itself when collected
    response = ask(client, cfg.gemini_model, cfg.file_search_store_name, question)
    print(response.text or "(the response has no text)")
    print()
    print(format_sources(extract_sources(response)))


if __name__ == "__main__":
    main()
