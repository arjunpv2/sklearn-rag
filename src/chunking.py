import json
import statistics
from collections import defaultdict
from pathlib import Path

SECTIONS_FILE = Path("data/processed/sections.jsonl")
OUT_DIR = Path("data/processed")
CHUNK_SIZE = 1000  # characters; same limit for both strategies
OVERLAP = 150
SEPARATORS = ["\n\n", "\n", ". ", " "]


def load_sections():
    with SECTIONS_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def split_recursive(text, size, seps):
    """Split on the biggest separator available, then merge pieces up to `size`."""
    if len(text) <= size:
        return [text]
    sep = next((s for s in seps if s in text), None)
    if sep is None:  # no separator left: hard cut
        return [text[i:i + size] for i in range(0, len(text), size)]
    rest = seps[seps.index(sep) + 1:]
    pieces = []
    for part in text.split(sep):
        if len(part) > size:
            pieces.extend(split_recursive(part, size, rest))
        else:
            pieces.append(part)
    chunks, cur = [], ""
    for p in pieces:
        if not cur:
            cur = p
        elif len(cur) + len(sep) + len(p) <= size:
            cur += sep + p
        else:
            chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


def add_overlap(chunks, overlap):
    out = chunks[:1]
    for prev, cur in zip(chunks, chunks[1:]):
        tail = prev[-overlap:]
        if " " in tail:
            tail = tail.split(" ", 1)[1]  # start at a word boundary
        out.append(f"{tail} {cur}" if tail else cur)
    return out


def split_text(text):
    return add_overlap(split_recursive(text, CHUNK_SIZE, SEPARATORS), OVERLAP)


def make_chunk(strategy, page, n, section_title, text):
    return {
        "chunk_id": f"{strategy}-{Path(page).stem}-{n:04d}",
        "text": text,
        "page": page,
        "section_title": section_title,
        "strategy": strategy,
    }


def fixed_chunks(sections):
    by_page = defaultdict(list)
    for s in sections:
        by_page[s["page"]].append(s)
    chunks = []
    for page, secs in by_page.items():
        # Rebuild the page as plain text: heading line, then body. No metadata survives.
        full = "\n\n".join(s["section_title"].split(" > ")[-1] + "\n" + s["text"] for s in secs)
        for n, piece in enumerate(split_text(full)):
            chunks.append(make_chunk("fixed", page, n, "", piece))
    return chunks


def header_chunks(sections):
    chunks, counters = [], defaultdict(int)
    for s in sections:
        pieces = split_text(s["text"]) if len(s["text"]) > CHUNK_SIZE else [s["text"]]
        for piece in pieces:
            n = counters[s["page"]]
            counters[s["page"]] += 1
            text = f'{s["section_title"]}\n\n{piece}'
            chunks.append(make_chunk("header", s["page"], n, s["section_title"], text))
    return chunks


def write_jsonl(chunks, path):
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def main():
    sections = load_sections()
    for name, fn in [("fixed", fixed_chunks), ("header", header_chunks)]:
        chunks = fn(sections)
        out = OUT_DIR / f"chunks_{name}.jsonl"
        write_jsonl(chunks, out)
        lens = [len(c["text"]) for c in chunks]
        print(f"{name:7} {len(chunks):5} chunks | min {min(lens)} | median {int(statistics.median(lens))} | max {max(lens)} -> {out}")


if __name__ == "__main__":
    main()