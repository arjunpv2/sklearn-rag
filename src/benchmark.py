import json
import statistics
import time
from pathlib import Path

from src.retrieve import retrieve

VARIANTS = ["fixed_dense", "header_dense", "header_hybrid", "header_hybrid_rerank"]
GOLDEN = Path("eval/golden.jsonl")
REPEATS = 3
FALLBACK = [
    "How do I avoid data leakage when scaling features inside cross-validation?",
    "Which clustering algorithm scales to very large n_samples?",
    "What does the n_estimators parameter do in a random forest?",
    "RandomizedSearchCV n_iter",
]


def load_questions():
    if GOLDEN.exists():
        with GOLDEN.open(encoding="utf-8") as f:
            qs = [json.loads(line)["question"] for line in f if line.strip()]
        if qs:
            return qs
    return FALLBACK


def main():
    questions = load_questions()
    print(f"{len(questions)} questions x {REPEATS} repeats per variant")
    print(f"{'variant':24} {'p50 ms':>8} {'p95 ms':>8}")
    for v in VARIANTS:
        retrieve(questions[0], v, k=5)  # warm-up: loads models, not timed
        times = []
        for q in questions:
            for _ in range(REPEATS):
                t0 = time.perf_counter()
                retrieve(q, v, k=5)
                times.append((time.perf_counter() - t0) * 1000)
        times.sort()
        p50 = statistics.median(times)
        p95 = times[min(len(times) - 1, int(0.95 * len(times)))]
        print(f"{v:24} {p50:8.0f} {p95:8.0f}")


if __name__ == "__main__":
    main()
