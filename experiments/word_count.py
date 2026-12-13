"""Count the words a reader sees in docs/index.html, excluding the reference list.

Counted: all visible text in <body>, including headings, figure titles,
captions, the multi-head diagram labels and the 'Method and limitations'
box. Excluded: the <ol class="refs"> list, <script>/<style>, and text that
JavaScript generates at runtime (axis ticks, tooltips, readouts).
Writes docs/wordcount.txt.
"""
import re
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HTML = ROOT / "docs" / "index.html"


class Collector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip = 0
        self.in_body = False
        self.parts = []
        self.stack = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "body":
            self.in_body = True
        skip = tag in ("script", "style", "svg") or (tag == "ol" and "refs" in a.get("class", ""))
        self.stack.append(skip)
        if skip:
            self.skip += 1

    def handle_endtag(self, tag):
        if self.stack and self.stack.pop():
            self.skip -= 1

    def handle_data(self, data):
        if self.in_body and not self.skip:
            self.parts.append(data)


def svg_words(html):
    # diagram labels are visible text too: count them separately
    words = 0
    for m in re.finditer(r"<svg[^>]*>(.*?)</svg>", html, re.S):
        texts = re.findall(r"<text[^>]*>([^<]*)</text>", m.group(1))
        words += sum(len(re.findall(r"[A-Za-z0-9][\w'’.-]*", t)) for t in texts)
    return words


def main():
    html = HTML.read_text()
    c = Collector()
    c.feed(html)
    text = " ".join(c.parts)
    words = re.findall(r"[A-Za-z0-9\[][\w'’\[\]./-]*", text)
    body = len(words)
    diag = svg_words(html)
    total = body + diag
    report = f"Words (excluding references): {total}\n  prose, headings, captions, method box: {body}\n  diagram labels: {diag}\nLimit: 1200\n"
    (ROOT / "docs" / "wordcount.txt").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
