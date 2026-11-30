"""Turn a mevzuat.gov.tr law page (Word-exported HTML) into plain text.

Usage:
    python ingest/html_to_text.py data/raw/TMK.html data/raw/TMK.txt

Each <p> paragraph becomes one line; spaces and line breaks inside a
paragraph are collapsed ("Madde\\n9 -" -> "Madde 9 -").
"""

import re
import sys
from html.parser import HTMLParser

BLOCK_TAGS = {"p", "pre", "div", "br", "tr", "li", "h1", "h2", "h3", "h4"}  # HMK uses <pre>
SKIP_TAGS = {"script", "style", "head", "title"}


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)  # &nbsp; -> \xa0, &amp; -> &
        self.lines: list[str] = []
        self._buf: list[str] = []
        self._skip = 0

    def _flush(self):
        text = "".join(self._buf).replace("­", "")  # invisible soft hyphens
        line = re.sub(r"\s+", " ", text).strip()
        if line:
            self.lines.append(line)
        self._buf = []

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self._skip += 1
        elif tag in BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS:
            self._skip = max(0, self._skip - 1)
        elif tag in BLOCK_TAGS:
            self._flush()

    def handle_data(self, data):
        if not self._skip:
            self._buf.append(data)


def html_to_text(html: str) -> str:
    p = _TextExtractor()
    p.feed(html)
    p.close()
    p._flush()
    return "\n".join(p.lines) + "\n"


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: python ingest/html_to_text.py <input.html> <output.txt>")
    with open(sys.argv[1], encoding="utf-8") as f:
        text = html_to_text(f.read())
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        f.write(text)
    print(f"{text.count(chr(10))} lines written to {sys.argv[2]}")


if __name__ == "__main__":
    main()
