"""Write articles as Markdown files named after their Zendesk URL."""

import logging
import re
from pathlib import Path
from urllib.parse import urlsplit

from kb_sync.zendesk import Article

logger = logging.getLogger(__name__)

# Every current html_url ends with "<id>-Title-Words" made of letters, digits and "-".
_SAFE_NAME = re.compile(r"[A-Za-z0-9-]+")


def article_filename(article: Article) -> str:
    """'<id>-Title-Words.md' from the end of html_url; '<id>.md' if the URL looks unusual."""
    name = urlsplit(article.html_url).path.rsplit("/", 1)[-1]
    # The id prefix keeps names unique; the character check keeps them safe on any OS.
    if not (_SAFE_NAME.fullmatch(name) and name.split("-", 1)[0] == str(article.id)):
        logger.warning("Unexpected article URL %s; naming the file by id", article.html_url)
        name = str(article.id)
    return f"{name}.md"


def build_document(article: Article, markdown: str) -> str:
    """Full file content: a header the bot can cite, then the article body."""
    return (
        f"# {article.title}\n\n"
        f"Article URL: {article.html_url}\n\n"
        f"Last updated: {article.updated_at}\n\n"
        f"{markdown}\n"
    )


def write_article(article: Article, markdown: str, out_dir: Path) -> Path:
    """Write one article into out_dir and return the file's path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / article_filename(article)
    # Fixed encoding and "\n" line endings give identical bytes (and hashes) on Windows and Linux.
    path.write_text(build_document(article, markdown), encoding="utf-8", newline="\n")
    return path
