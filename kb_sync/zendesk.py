"""Fetch help-center articles from the public Zendesk Help Center API (no auth needed)."""

import logging

import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://support.optisigns.com"
TIMEOUT_SECONDS = 30  # without a timeout, requests can wait forever on a stuck connection


def articles_url(locale: str) -> str:
    """URL of the first page of articles for a locale, e.g. 'en-us'."""
    return f"{BASE_URL}/api/v2/help_center/{locale}/articles.json"


def fetch_page(url: str, params: dict | None = None) -> dict:
    """GET one page of the articles API and return the parsed JSON body."""
    logger.debug("GET %s params=%s", url, params)
    response = requests.get(url, params=params, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()  # turn 4xx/5xx into an exception instead of bad data
    return response.json()
