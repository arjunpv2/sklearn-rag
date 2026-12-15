import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.retrieve import retrieve
from src.generate import generate, build_prompt, _cache_path

VARIANTS = ["fixed_dense", "header_hybrid_rerank"]
PAUSE = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0  # seconds between new API calls
OUT = Path("eval/answers.jsonl")

questions = [json.loads(l) for l in open("eval/golden.jsonl", encoding="utf-8") if l.strip()]
done = set()
if OUT.exists():
    done = {(r["id"], r["variant"]) for r in map(json.loads, open(OUT, encoding="utf-8"))}

with open(OUT, "a", encoding="utf-8") as f:
    for variant in VARIANTS:
        for q in questions:
            if (q["id"], variant) in done:
                continue
            chunks = retrieve(q["question"], variant, k=5)
            cached = _cache_path(build_prompt(q["question"], chunks)).exists()
            res = generate(q["question"], chunks)
            f.write(json.dumps({
                "id": q["id"], "variant": variant, "question": q["question"],
                "answerable": q["answerable"], "answer": res["answer"],
                "citations": res["citations"],
                "contexts": [c["text"] for c in chunks],
            }, ensure_ascii=False) + "\n")
            f.flush()
            print(variant, q["id"], "(cached)" if cached else "")
            if not cached:
                time.sleep(PAUSE)
