"""Fetch help-center articles from the public Zendesk Help Center API (no auth needed)."""

import logging
from dataclasses import dataclass

import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://support.optisigns.com"
TIMEOUT_SECONDS = 30  # without a timeout, requests can wait forever on a stuck connection
PER_PAGE = 100  # Zendesk's maximum page size: ~400 articles -> 4 requests


class ZendeskError(Exception):
    """Raised when the API answers but the result is unusable (e.g. no articles)."""


@dataclass(frozen=True)
class Article:
    id: int
    title: str
    html_url: str
    updated_at: str  # ISO 8601 string as Zendesk sends it, e.g. "2025-01-31T10:00:00Z"
    body_html: str


def articles_url(locale: str) -> str:
    """URL of the first page of articles for a locale, e.g. 'en-us'."""
    return f"{BASE_URL}/api/v2/help_center/{locale}/articles.json"


def fetch_page(url: str, params: dict | None = None) -> dict:
    """GET one page of the articles API and return the parsed JSON body."""
    logger.debug("GET %s params=%s", url, params)
    response = requests.get(url, params=params, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()  # turn 4xx/5xx into an exception instead of bad data
    return response.json()


def _to_article(item: dict) -> Article:
    """Keep only the fields we need from one raw API article."""
    return Article(
        id=item["id"],
        title=item["title"],
        html_url=item["html_url"],
        updated_at=item["updated_at"],
        body_html=item["body"] or "",  # guard against a null body
    )


def fetch_articles(locale: str, max_articles: int | None = None) -> list[Article]:
    """Fetch articles for a locale, following pagination, stopping at max_articles."""
    articles: list[Article] = []
    url: str | None = articles_url(locale)
    params: dict | None = {"per_page": PER_PAGE}

    while url:
        page = fetch_page(url, params)
        articles.extend(_to_article(item) for item in page["articles"])
        if max_articles is not None and len(articles) >= max_articles:
            articles = articles[:max_articles]
            break
        url = page["next_page"]  # None on the last page, which ends the loop
        params = None  # next_page already carries per_page in its query string

    # Zendesk answers 200 with an empty list for an unknown locale, so check explicitly.
    if not articles:
        raise ZendeskError(f"No articles returned for locale {locale!r}; check ZENDESK_LOCALE")

    logger.info("Fetched %d articles (locale=%s)", len(articles), locale)
    return articles
