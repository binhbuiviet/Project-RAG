from pathlib import Path

import pytest

from kb_sync.files import article_filename, build_document, remove_stale_files, write_article
from kb_sync.zendesk import Article

BASE = "https://support.optisigns.com/hc/en-us/articles/"


def make_article(html_url: str, article_id: int = 123, title: str = "We’ll test") -> Article:
    return Article(
        id=article_id,
        title=title,
        html_url=html_url,
        updated_at="2026-12-11T18:06:45Z",
        body_html="<p>unused</p>",
    )


def test_filename_comes_from_the_end_of_html_url() -> None:
    article = make_article(BASE + "123-How-to-Use-Trash")
    assert article_filename(article) == "123-How-to-Use-Trash.md"


@pytest.mark.parametrize(
    "html_url",
    [
        BASE + "123-Caf%C3%A9-Menu",  # percent-encoded characters
        BASE + "999-Other-Article",  # id in the URL does not match the article
        BASE + "1234-Prefix-Lookalike",  # starts with "123" but is a different id
        BASE + "123-Tips_and.Tricks",  # characters outside letters, digits and "-"
    ],
)
def test_unusual_urls_fall_back_to_the_id(html_url: str) -> None:
    assert article_filename(make_article(html_url)) == "123.md"


def test_build_document_header_then_body() -> None:
    article = make_article(BASE + "123-X", title="How to Use Trash")
    assert build_document(article, "Body text.") == (
        "# How to Use Trash\n\n"
        f"Article URL: {BASE}123-X\n\n"
        "Last updated: 2026-12-11T18:06:45Z\n\n"
        "Body text.\n"
    )


def test_write_article_uses_utf8_and_lf_only(tmp_path: Path) -> None:
    article = make_article(BASE + "123-X")
    path = write_article(article, "line 1\nline 2", tmp_path / "out")  # folder is created

    assert path == tmp_path / "out" / "123-X.md"
    data = path.read_bytes()
    assert b"\r\n" not in data  # no Windows line endings
    assert "We’ll test".encode("utf-8") in data  # curly quote stored as UTF-8


def test_remove_stale_files_only_touches_unlisted_md_files_in_that_folder(tmp_path: Path) -> None:
    for name in ("keep.md", "stale.md", "notes.txt"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.md").write_text("x", encoding="utf-8")

    deleted = remove_stale_files(tmp_path, keep={"keep.md"})

    assert deleted == 1
    assert not (tmp_path / "stale.md").exists()
    assert (tmp_path / "keep.md").exists()  # listed in keep
    assert (tmp_path / "notes.txt").exists()  # not a .md file
    assert (tmp_path / "sub" / "nested.md").exists()  # not directly in the folder
