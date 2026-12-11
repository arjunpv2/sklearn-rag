import json
import sys

norm = lambda s: " ".join(s.split())
sections = [norm(json.loads(l)["text"]) for l in open("data/processed/sections.jsonl", encoding="utf-8")]

bad = 0
checked = 0
for line in open("eval/golden.jsonl", encoding="utf-8"):
    if not line.strip():
        continue
    q = json.loads(line)
    if not q["answerable"]:
        continue
    checked += 1
    if not any(norm(q["answer_span"]) in s for s in sections):
        print("SPAN NOT FOUND:", q["id"])
        bad += 1

print(f"checked {checked} answerable questions:",
      "all spans found" if bad == 0 else f"{bad} spans not found")
sys.exit(1 if bad else 0)
