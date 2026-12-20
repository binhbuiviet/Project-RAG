"""Load settings from environment variables (and a local .env file, if present)."""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv


class ConfigError(Exception):
    """Raised when a required setting is missing or invalid."""


@dataclass(frozen=True)
class Config:
    api_key: str = field(repr=False)  # repr=False keeps the key out of logs and prints
    file_search_store_name: str | None
    gemini_model: str | None
    max_articles: int | None  # None means "all articles"
    output_dir: str
    zendesk_locale: str
    log_level: str


def _get(name: str) -> str | None:
    """Return the variable's value, treating unset and empty ("") the same way."""
    value = os.environ.get(name, "").strip()
    return value or None


def _parse_max_articles(raw: str | None) -> int | None:
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"MAX_ARTICLES must be a whole number, got {raw!r}") from None
    if value <= 0:
        raise ConfigError(f"MAX_ARTICLES must be positive, got {value}")
    return value


def load_config() -> Config:
    """Build a Config from the environment; a local .env fills in anything not already set."""
    # No-op when there is no .env (Docker, GitHub Actions); never overrides real env vars.
    load_dotenv()

    api_key = _get("GEMINI_API_KEY") or _get("API_KEY")
    if api_key is None:
        raise ConfigError(
            "Missing Gemini API key: set GEMINI_API_KEY (or API_KEY) "
            "in the environment or in .env"
        )

    return Config(
        api_key=api_key,
        file_search_store_name=_get("FILE_SEARCH_STORE_NAME"),
        gemini_model=_get("GEMINI_MODEL"),
        max_articles=_parse_max_articles(_get("MAX_ARTICLES")),
        output_dir=_get("OUTPUT_DIR") or "articles",
        zendesk_locale=_get("ZENDESK_LOCALE") or "en-us",
        log_level=(_get("LOG_LEVEL") or "INFO").upper(),
    )
