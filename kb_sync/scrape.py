"""Scrape step: Zendesk articles -> clean Markdown files in OUTPUT_DIR.

Run it on its own with:  python -m kb_sync.scrape
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from kb_sync.config import Config, load_config
from kb_sync.files import remove_stale_files, write_article
from kb_sync.markdown_convert import html_to_markdown
from kb_sync.zendesk import Article, fetch_articles

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScrapedArticle:
    article: Article
    path: Path  # the Markdown file written for this article


def scrape(config: Config) -> list[ScrapedArticle]:
    """Fetch, convert and write every article, then delete files of articles that are gone."""
    out_dir = Path(config.output_dir)
    # fetch_articles raises on network errors or zero articles, so we never reach the
    # deletion below with an empty or partial list.
    articles = fetch_articles(config.zendesk_locale, config.max_articles)

    scraped: list[ScrapedArticle] = []
    for article in articles:
        markdown = html_to_markdown(article.body_html, article.html_url)
        scraped.append(ScrapedArticle(article, write_article(article, markdown, out_dir)))

    deleted = remove_stale_files(out_dir, keep={item.path.name for item in scraped})

    logger.info(
        "Scrape done: wrote %d files to %s/, deleted %d stale files",
        len(scraped), out_dir, deleted,
    )
    return scraped


if __name__ == "__main__":
    cfg = load_config()
    logging.basicConfig(
        level=cfg.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    scrape(cfg)
