import hashlib
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
CACHE_DIR = Path("llm_cache")
NOT_FOUND = "Not found in the documentation."

RULES = (
    "Answer ONLY using the context below. Do not use outside knowledge. "
    "Cite the chunk ids you used in square brackets, e.g. [header-page-0001], "
    "after the claims they support. "
    f"If the answer is not in the context, reply exactly: {NOT_FOUND}"
)

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = genai.Client()  # reads GEMINI_API_KEY
    return _client


def build_prompt(query, chunks):
    ctx = "\n\n".join(f"[{c['chunk_id']}]\n{c['text']}" for c in chunks)
    return f"{RULES}\n\nContext:\n{ctx or '(no context)'}\n\nQuestion: {query}"


def _cache_path(prompt):
    key = hashlib.sha256(f"{MODEL}\n{prompt}".encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{key}.json"


def _call_llm(prompt, retries=4):
    """Call Gemini with a simple retry for rate limits and temporary errors."""
    for attempt in range(retries):
        try:
            resp = _get_client().models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0),
            )
            return (resp.text or "").strip()
        except Exception as e:  # rate limit or temporary error
            if attempt == retries - 1:
                raise
            wait = 5 * 2**attempt
            print(f"[generate] error ({type(e).__name__}), retrying in {wait}s")
            time.sleep(wait)


def extract_citations(answer, chunks):
    """Keep only cited ids that really are among the chunks we passed in."""
    valid = {c["chunk_id"] for c in chunks}
    seen = []
    for token in re.findall(r"\[([^\[\]]+)\]", answer):
        for cid in re.split(r"[,\s]+", token.strip()):
            if cid in valid and cid not in seen:
                seen.append(cid)
    return seen


def generate(query, chunks):
    prompt = build_prompt(query, chunks)
    path = _cache_path(prompt)
    if path.exists():
        answer = json.loads(path.read_text(encoding="utf-8"))["answer"]
    else:
        answer = _call_llm(prompt)
        CACHE_DIR.mkdir(exist_ok=True)
        path.write_text(json.dumps({"answer": answer}, ensure_ascii=False), encoding="utf-8")
    refused = answer.startswith(NOT_FOUND)
    return {"answer": answer, "citations": [] if refused else extract_citations(answer, chunks)}
