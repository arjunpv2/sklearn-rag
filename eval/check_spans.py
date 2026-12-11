import json
norm = lambda s: " ".join(s.split())
secs = [json.loads(l) for l in open("data/processed/sections.jsonl")]
for q in map(json.loads, open("eval/golden.jsonl")):
    if q["answerable"]:
        ok = any(norm(q["answer_span"]) in norm(s["text"]) for s in secs)
        print(q["id"], "OK" if ok else "SPAN NOT FOUND")
