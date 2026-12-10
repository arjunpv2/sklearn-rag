import json
import re
from pathlib import Path

from bs4 import BeautifulSoup, Tag

RAW_DIR = Path("data/raw")
OUT_FILE = Path("data/processed/sections.jsonl")

# Tried in order; the first one that exists on the page is used as the content area
CONTAINER_SELECTORS = ["article.bd-article", "main#main-content", "div.body", "main", "div[role=main]"]
# Page furniture and example-gallery thumbnails that are not documentation text
REMOVE_SELECTORS = [
    "script", "style", "nav", "footer", "a.headerlink",
    "div.sphx-glr-thumbcontainer", "div.sphx-glr-footer",
    "div.sphx-glr-download", "div.sphx-glr-clear", "div.prev-next-area",
]
HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4}
MIN_CHARS = 40  # skip sections with almost no text


def clean(text):
    return re.sub(r"\s+", " ", text).strip()

def table_to_text(table):
    rows = []
    for tr in table.find_all("tr"):
        cells = [clean(c.get_text(" ")) for c in tr.find_all(["th", "td"])]
        if cells:
            rows.append(cells)
    if not rows:
        return ""
    header, body = rows[0], rows[1:]
    if not body:
        return " | ".join(header)
    lines = []
    for row in body:
        if len(row) == len(header):
            lines.append("; ".join(f"{h}: {v}" for h, v in zip(header, row)))
        else:  # irregular row (merged cells): keep the text, drop the labels
            lines.append(" | ".join(row))
    return "\n".join(lines)

def parse_page(path):
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    root = None
    for sel in CONTAINER_SELECTORS:
        root = soup.select_one(sel)
        if root:
            print(f"  [{path.name}] content container: {sel}")
            break
    if root is None:
        raise ValueError(f"No content container found in {path.name}")
    for sel in REMOVE_SELECTORS:
        for el in root.select(sel):
            el.decompose()

    sections, stack, buf = [], [], []

    def flush():
        text = "\n\n".join(buf).strip()
        buf.clear()
        if stack and len(text) >= MIN_CHARS:
            sections.append({
                "page": path.name,
                "section_title": " > ".join(title for _, title in stack),
                "level": stack[-1][0],
                "text": text,
            })

    def walk(node):
        for child in node.children:
            if not isinstance(child, Tag):
                continue
            if child.name in HEADINGS:
                flush()
                level = HEADINGS[child.name]
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, clean(child.get_text()).rstrip("#¶ ")))
            elif child.name == "pre":
                buf.append(child.get_text().strip("\n"))
            elif child.name == "div" and "math" in (child.get("class") or []):
                buf.append(clean(child.get_text()))
            elif child.name in ("p", "dl"):
                buf.append(clean(child.get_text()))
            elif child.name == "table":
                buf.append(table_to_text(child))
            elif child.name in ("ul", "ol"):
                for li in child.find_all("li", recursive=False):
                    buf.append("- " + clean(li.get_text()))
            else:
                walk(child)

    walk(root)
    flush()
    return sections


def main():
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with OUT_FILE.open("w", encoding="utf-8") as f:
        for path in sorted(RAW_DIR.glob("*.html")):
            sections = parse_page(path)
            for i, sec in enumerate(sections):
                sec = {"section_id": f"{path.stem}-{i:03d}", **sec}
                f.write(json.dumps(sec, ensure_ascii=False) + "\n")
            chars = sum(len(s["text"]) for s in sections)
            print(f"{path.name:45} {len(sections):4} sections {chars:8} chars")
            total += len(sections)
    print(f"\n{total} sections -> {OUT_FILE}")


if __name__ == "__main__":
    main()