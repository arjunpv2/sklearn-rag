import csv
import json
from pathlib import Path

from src.retrieve import retrieve

GOLDEN = Path("eval/golden.jsonl")
PROCESSED = Path("data/processed")
OUT_DIR = Path("analysis")
VARIANTS = ["fixed_dense", "header_dense", "header_hybrid", "header_hybrid_rerank"]
K = 5       # the metric cutoff
DEPTH = 20  # how deep we look, so a near miss can be told apart from a total miss
MISS = DEPTH + 1

# (new variant, old variant, title): what changed when moving from old to new
COMPARISONS = [
    ("header_dense", "fixed_dense", "Chunking: header-aware vs fixed (both dense)"),
    ("header_hybrid", "header_dense", "Fusion: hybrid (BM25 + dense, RRF) vs dense only"),
    ("header_hybrid_rerank", "header_hybrid", "Reranking: cross-encoder vs hybrid alone"),
]


def norm(s):
    return " ".join(s.split())


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def first_hit(span, chunks):
    for i, c in enumerate(chunks, start=1):
        if span in norm(c["text"]):
            return i
    return MISS


def label(c):
    if c["section_title"]:
        return c["section_title"]
    return c["page"] + " | " + norm(c["text"])[:60] + "..."


def show(rank):
    return str(rank) if rank <= DEPTH else ">" + str(DEPTH)


def recall(rows, v):
    return sum(r["rank"][v] <= K for r in rows) / len(rows)


def mrr(rows, v):
    return sum(1 / r["rank"][v] if r["rank"][v] <= K else 0 for r in rows) / len(rows)


def collect():
    golden = [q for q in load_jsonl(GOLDEN) if q.get("answerable")]
    sections = load_jsonl(PROCESSED / "sections.jsonl")
    corpus = {
        s: [norm(c["text"]) for c in load_jsonl(PROCESSED / ("chunks_" + s + ".jsonl"))]
        for s in ("fixed", "header")
    }
    rows = []
    for q in golden:
        span = norm(q["answer_span"])
        row = {
            "id": q["id"], "type": q.get("type", ""), "question": q["question"],
            "page": q.get("page", ""), "span": span,
            "where": [s["section_title"] for s in sections if span in norm(s["text"])],
            "in_fixed_chunk": any(span in t for t in corpus["fixed"]),
            "in_header_chunk": any(span in t for t in corpus["header"]),
            "rank": {}, "top": {}, "pages": {},
        }
        for v in VARIANTS:
            res = retrieve(q["question"], v, k=DEPTH)
            row["rank"][v] = first_hit(span, res)
            row["top"][v] = [label(c) for c in res[:K]]
            row["pages"][v] = [c["page"] for c in res[:K]]
        rows.append(row)
    return rows


def hint(r, new, old):
    notes = []
    chunk_kind = "header" if "header" in new else "fixed"
    if not r["in_" + chunk_kind + "_chunk"]:
        notes.append("the answer span is not inside any single " + chunk_kind +
                     " chunk (it straddles a chunk boundary, or differs from the parsed text)")
    if r["page"]:
        found = r["page"] in r["pages"][new]
        notes.append("the right page (" + r["page"] + ") " +
                     ("is" if found else "is NOT") + " among " + new + "'s top 5")
    notes.append(old + " had the answer at rank " + show(r["rank"][old]) +
                 ", " + new + " at rank " + show(r["rank"][new]))
    return "; ".join(notes)


def main():
    rows = collect()
    OUT_DIR.mkdir(exist_ok=True)

    with (OUT_DIR / "ranks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "type"] + VARIANTS)
        for r in rows:
            w.writerow([r["id"], r["type"]] + [show(r["rank"][v]) for v in VARIANTS])

    out = ["# Failure analysis", "",
           str(len(rows)) + " answerable questions. Hit = the answer span is inside a "
           "top-" + str(K) + " chunk. Ranks are checked up to " + str(DEPTH) + ".", "",
           "## Summary (should match T2's Recall@5 and MRR)", "",
           "| Variant | Recall@5 | MRR |", "|---|---|---|"]
    for v in VARIANTS:
        out.append("| " + v + " | " + format(recall(rows, v), ".3f") + " | " + format(mrr(rows, v), ".3f") + " |")
    out.append("")

    for new, old, title in COMPARISONS:
        better = [r for r in rows if r["rank"][new] <= K and r["rank"][new] < r["rank"][old]]
        worse = [r for r in rows if r["rank"][old] <= K and r["rank"][new] > r["rank"][old]]
        same = len(rows) - len(better) - len(worse)
        out += ["## " + title, "",
                "Better: " + str(len(better)) + " | Worse: " + str(len(worse)) + " | Unchanged: " + str(same), ""]
        for r in worse:
            out += ["### " + r["id"] + " (" + r["type"] + "): " + r["question"], "",
                    "- Answer lives in: " + (" / ".join(r["where"]) or "NOT FOUND in sections"),
                    "- Why it may have happened: " + hint(r, new, old),
                    "- " + old + " top 5: " + "; ".join(r["top"][old]),
                    "- " + new + " top 5: " + "; ".join(r["top"][new]), ""]

    all_miss = [r for r in rows if all(r["rank"][v] > K for v in VARIANTS)]
    out += ["## Missed by every variant (" + str(len(all_miss)) + ")", ""]
    for r in all_miss:
        out += ["### " + r["id"] + " (" + r["type"] + "): " + r["question"], "",
                "- Answer lives in: " + (" / ".join(r["where"]) or "NOT FOUND in sections"),
                "- Span inside one fixed chunk: " + str(r["in_fixed_chunk"]) +
                " | inside one header chunk: " + str(r["in_header_chunk"]),
                "- header_hybrid_rerank top 5: " + "; ".join(r["top"]["header_hybrid_rerank"]), ""]

    (OUT_DIR / "failure_report.md").write_text("\n".join(out), encoding="utf-8")

    print("variant                  Recall@5    MRR")
    for v in VARIANTS:
        print(f"{v:24} {recall(rows, v):8.3f} {mrr(rows, v):6.3f}")
    print("\nWrote analysis/failure_report.md and analysis/ranks.csv")


if __name__ == "__main__":
    main()
