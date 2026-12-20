"""Convert Zendesk article HTML to Markdown."""

from bs4 import BeautifulSoup
from markdownify import ATX, BACKSLASH, MarkdownConverter

_converter = MarkdownConverter(
    heading_style=ATX,  # "## Title" instead of a title underlined with "-----"
    bullets="-",  # the same bullet at every nesting level
    newline_style=BACKSLASH,  # <br> -> "\" at line end, not two invisible trailing spaces
    table_infer_header=True,  # most tables here have no <th>: use the first row as header
    escape_underscores=False,  # keep names like file_name readable instead of file\_name
)


def html_to_markdown(html: str) -> str:
    """Convert article HTML to Markdown: ATX headings, fenced code, lists, tables."""
    soup = BeautifulSoup(html, "html.parser")
    # Zendesk breaks lines inside <pre> with <br>. Inside a code block a "\" would be
    # shown literally and corrupt the code, so use real newlines there instead.
    for br in soup.select("pre br"):
        br.replace_with("\n")
    return _converter.convert_soup(soup).strip()
