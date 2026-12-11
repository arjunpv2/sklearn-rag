import json
import sys
from pathlib import Path

# let "from src.retrieve import ..." work when running this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.retrieve import retrieve

VARIANTS = ["fixed_dense", "header_dense", "header_hybrid", "header_hybrid_rerank"]
K = 5
norm = lambda s: " ".join(s.split())


def load_questions():
    with open("eval/golden.jsonl", encoding="utf-8") as f:
        qs = [json.loads(line) for line in f if line.strip()]
    return [q for q in qs if q["answerable"]]  # unanswerable ones are skipped here


def first_hit_rank(span, chunks):
    """1-based rank of the first chunk containing the span, or None."""
    for rank, chunk in enumerate(chunks, start=1):
        if norm(span) in norm(chunk["text"]):
            return rank
    return None


def main():
    questions = load_questions()
    print(f"{len(questions)} answerable questions, k={K}\n")
    print(f"{'variant':24} {'Recall@5':>9} {'MRR':>7}")
    misses = {}
    for variant in VARIANTS:
        ranks = []
        for q in questions:
            chunks = retrieve(q["question"], variant, k=K)
            ranks.append(first_hit_rank(q["answer_span"], chunks))
        recall = sum(r is not None for r in ranks) / len(ranks)
        mrr = sum(1 / r for r in ranks if r) / len(ranks)
        misses[variant] = [q["id"] for q, r in zip(questions, ranks) if r is None]
        print(f"{variant:24} {recall:9.2f} {mrr:7.3f}")
    print("\nMissed questions per variant:")
    for variant, ids in misses.items():
        print(f"  {variant:24} {ids or 'none'}")


if __name__ == "__main__":
    main()
