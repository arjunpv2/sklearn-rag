# Team contract

## Ownership
- T1: src/parse.py, src/chunking.py, src/index.py, src/retrieve.py
- T2: eval/, src/generate.py, src/api.py
- Shared: README.md, requirements.txt, CONTRACT.md (changes go through a PR)

## Chunk format
```python
{"chunk_id": str, "text": str, "page": str, "section_title": str, "strategy": "fixed" | "header"}
```

## Variant names (used everywhere)
- fixed_dense
- header_dense
- header_hybrid
- header_hybrid_rerank

## Functions
```python
# src/retrieve.py (T1)
retrieve(query: str, variant: str, k: int = 5) -> list[dict]   # chunks in the format above

# src/generate.py (T2)
generate(query: str, chunks: list[dict]) -> dict   # {"answer": str, "citations": [chunk_id, ...]}
```

## Golden set (eval/golden.jsonl, one JSON object per line)
```json
{"id": "q001", "question": "...", "answer_span": "exact text copied from the docs", "page": "modules_ensemble.html", "answerable": true, "type": "parameter | concept | comparison | multi-section | unanswerable"}
```
Unanswerable questions use `"answer_span": null` and `"answerable": false`.
A retrieved chunk counts as a hit if it contains the answer_span.

## Git rules
- Never commit directly to main.
- Branch names: feat/<short-name>. Open a PR; the other person reviews and merges.
- git pull before you start work. Commit small and often.
- Never commit .env, data/raw/, or chroma_db/.