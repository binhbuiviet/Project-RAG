import pytest

from kb_sync.markdown_convert import clean_url, html_to_markdown

ARTICLE_URL = "https://support.optisigns.com/hc/en-us/articles/123-Example"


def convert(html: str) -> str:
    return html_to_markdown(html, ARTICLE_URL)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        # relative path -> absolute on the same site
        ("/attachments/token/abc/?name=x.png",
         "https://support.optisigns.com/attachments/token/abc/?name=x.png"),
        # in-page anchor -> the article's own URL + anchor
        ("#h_01ABC", ARTICLE_URL + "#h_01ABC"),
        # protocol-relative (common for iframes) -> https
        ("//www.youtube.com/embed/xyz", "https://www.youtube.com/embed/xyz"),
        # tracking param removed, other params kept
        ("https://support.optisigns.com/hc/en-us/articles/9?ref=related",
         "https://support.optisigns.com/hc/en-us/articles/9"),
        ("https://example.com/p?a=1&ref=x&b=2", "https://example.com/p?a=1&b=2"),
        # already clean absolute URLs and mailto links are unchanged
        ("https://example.com/a%20b?q=1", "https://example.com/a%20b?q=1"),
        ("mailto:support@optisigns.com", "mailto:support@optisigns.com"),
    ],
)
def test_clean_url(url: str, expected: str) -> None:
    assert clean_url(url, ARTICLE_URL) == expected


def test_br_inside_pre_becomes_real_newline() -> None:
    md = convert("<p>one<br>two</p><pre>a<br>b</pre>")
    assert "one\\\ntwo" in md  # <br> outside code: Markdown line break
    assert "```\na\nb\n```" in md  # inside code: plain newline, no backslash


def test_related_articles_block_is_removed_but_content_around_it_is_kept() -> None:
    html = (
        "<p>Body text.</p><hr><p><a name='RelatedArticles'></a></p>"
        "<h2>Related Articles</h2><ul><li><a href='/x?ref=related'>Other</a></li></ul>"
        "<h3>That's all!</h3><p>Contact support.</p>"
    )
    md = convert(html)
    assert "Related Articles" not in md
    assert "Other" not in md
    assert "---" not in md  # the <hr> before the block is gone too
    assert md.startswith("Body text.")
    assert "That's all!" in md and "Contact support." in md


def test_previous_and_next_article_lines_are_removed() -> None:
    html = (
        "<p>Keep me.</p>"
        "<p><strong>Previous Article - <a href='/a'>A</a></strong></p>"
        "<p><strong>Next Article - <a href='/b'>B</a></strong></p>"
    )
    assert convert(html) == "Keep me."


def test_iframe_and_video_become_links() -> None:
    html = (
        "<p><iframe src='//www.youtube.com/embed/xyz'></iframe></p>"
        "<video><source src='/hc/video.mp4'></video>"
        "<iframe></iframe>"  # no source at all: dropped
    )
    md = convert(html)
    assert "[Embedded media](https://www.youtube.com/embed/xyz)" in md
    assert "[Embedded media](https://support.optisigns.com/hc/video.mp4)" in md
    assert md.count("Embedded media") == 2


def test_links_and_images_are_absolute_without_tracking() -> None:
    html = "<p><a href='#step-2'>Step 2</a> <img src='/attachments/i.png'></p>"
    md = convert(html)
    assert f"[Step 2]({ARTICLE_URL}#step-2)" in md
    assert "![](https://support.optisigns.com/attachments/i.png)" in md


def test_unknown_empty_tag_is_restored_as_text() -> None:
    html = '<p><strong>Authorized as <your name="name"></your></strong>.</p>'
    assert convert(html) == "**Authorized as `<your name>`**."


def test_known_or_non_word_tags_are_not_turned_into_text() -> None:
    html = "<p>a<br>b</p><p>Word junk<o:p></o:p></p><p><span></span>end</p>"
    md = convert(html)
    assert "<" not in md  # nothing restored: br/span are HTML, o:p is not a plain word


def test_whitespace_is_normalized() -> None:
    html = "<p>a&nbsp;b   </p><p>&nbsp;</p><p></p><p>&nbsp;</p><p>c</p>"
    assert convert(html) == "a b\n\nc"
