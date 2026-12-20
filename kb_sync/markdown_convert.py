"""Convert Zendesk article HTML to clean Markdown."""

import re
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup
from markdownify import ATX, BACKSLASH, MarkdownConverter

_converter = MarkdownConverter(
    heading_style=ATX,  # "## Title" instead of a title underlined with "-----"
    bullets="-",  # the same bullet at every nesting level
    newline_style=BACKSLASH,  # <br> -> "\" at line end, not two invisible trailing spaces
    table_infer_header=True,  # most tables here have no <th>: use the first row as header
    escape_underscores=False,  # keep names like file_name readable instead of file\_name
)

# Standard HTML element names. An unknown, empty tag such as <your name="name"></your>
# is really text like "<your name>" that the editor saved as a tag.
_KNOWN_TAGS = frozenset("""
    a abbr address area article aside audio b bdi bdo big blockquote body br button canvas
    caption center cite code col colgroup data dd del details dfn div dl dt em embed
    fieldset figcaption figure font footer form h1 h2 h3 h4 h5 h6 head header hr html i
    iframe img input ins kbd label legend li link main map mark meta nav noscript object ol
    option p picture pre q s samp script section select small source span strike strong
    style sub summary sup svg table tbody td template textarea tfoot th thead time title tr
    track tt u ul var video wbr
""".split())

_NAV_LINE = re.compile(r"^(Previous|Next) Article\b")


def clean_url(url: str, base_url: str) -> str:
    """Make a URL absolute (relative paths, '#anchors') and drop the 'ref' tracking param."""
    parts = urlsplit(urljoin(base_url, url))
    params = parse_qsl(parts.query, keep_blank_values=True)
    if any(key == "ref" for key, _ in params):  # rebuild only when needed: keeps encoding as-is
        parts = parts._replace(query=urlencode([(k, v) for k, v in params if k != "ref"]))
    return urlunsplit(parts)


def _remove_related_articles(soup: BeautifulSoup) -> None:
    """Drop the block Zendesk appends: <hr>, the anchor, the heading and its link list."""
    heading = soup.find(
        lambda t: t.name in ("h2", "h3") and t.get_text(strip=True) == "Related Articles"
    )
    if heading is None:
        return
    to_remove = [heading]
    nxt = heading.find_next_sibling()
    if nxt is not None and nxt.name == "ul":
        to_remove.append(nxt)
    prev = heading.find_previous_sibling()
    if prev is not None and prev.find("a", attrs={"name": "RelatedArticles"}):
        to_remove.append(prev)
        prev = prev.find_previous_sibling()
    if prev is not None and prev.name == "hr":
        to_remove.append(prev)
    for element in to_remove:
        element.decompose()


def _remove_prev_next_links(soup: BeautifulSoup) -> None:
    for p in soup.find_all("p"):
        if _NAV_LINE.match(p.get_text(strip=True)):
            p.decompose()


def _restore_text_tags(soup: BeautifulSoup) -> None:
    """Turn unknown empty tags back into text, shown as code: `<your name>`."""
    for tag in soup.find_all(
        lambda t: t.name not in _KNOWN_TAGS and t.name.isalpha() and not t.contents
    ):
        code = soup.new_tag("code")
        code.string = "<" + " ".join([tag.name, *tag.attrs]) + ">"
        tag.replace_with(code)


def _replace_embeds(soup: BeautifulSoup) -> None:
    """Keep iframes and videos as a plain link instead of silently losing them."""
    for tag in soup.find_all(["iframe", "video"]):
        src = tag.get("src") or (tag.find("source") or {}).get("src")
        if not src:
            tag.decompose()
            continue
        link = soup.new_tag("a", href=src)
        link.string = "Embedded media"
        tag.replace_with(link)


def _fix_links(soup: BeautifulSoup, base_url: str) -> None:
    for tag in soup.find_all(["a", "img"]):
        attr = "href" if tag.name == "a" else "src"
        if tag.get(attr):
            tag[attr] = clean_url(tag[attr], base_url)


def _tidy(markdown: str) -> str:
    markdown = markdown.replace("\xa0", " ")  # non-breaking spaces from &nbsp;
    markdown = re.sub(r"[ \t]+\n", "\n", markdown)  # trailing spaces
    markdown = re.sub(r"\n{3,}", "\n\n", markdown)  # at most one blank line in a row
    return markdown.strip()


def html_to_markdown(html: str, base_url: str) -> str:
    """Convert article HTML to clean Markdown; base_url is the article's own URL."""
    soup = BeautifulSoup(html, "html.parser")
    _remove_related_articles(soup)
    _remove_prev_next_links(soup)
    _restore_text_tags(soup)
    _replace_embeds(soup)  # before _fix_links, so embed URLs get cleaned too
    _fix_links(soup, base_url)
    # Zendesk breaks lines inside <pre> with <br>. Inside a code block a "\" would be
    # shown literally and corrupt the code, so use real newlines there instead.
    for br in soup.select("pre br"):
        br.replace_with("\n")
    return _tidy(_converter.convert_soup(soup))
