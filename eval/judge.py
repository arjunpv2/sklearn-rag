import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gemini-3.5-flash")  # different from the generator on purpose
PAUSE = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
ONLY = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None  # e.g. q002,q003,q011
IN, OUT = Path("eval/answers.jsonl"), Path("eval/judge_scores.jsonl")
CACHE = Path("llm_cache")
NOT_FOUND = "Not found in the documentation."

client = genai.Client()

FAITH = """You are a strict grader. Below are CONTEXT passages and an ANSWER written from them.
1. Split the ANSWER into its individual factual claims (ignore the [chunk-id] citation markers).
2. For each claim, decide whether the CONTEXT supports it. A claim is supported only if the context
   states it or it follows directly from it. Do NOT use outside knowledge.
Reply with JSON only: {{"claims": [{{"claim": "...", "supported": true}}]}}

CONTEXT:
{context}

ANSWER:
{answer}"""

RELEV = """You are a strict grader. Split the ANSWER into its sentences (ignore the [chunk-id] citation markers).
For each sentence decide whether it is ON TOPIC: it helps answer the QUESTION as asked. A sentence about a different
subject, method, class or library than the one the QUESTION asks about is OFF TOPIC, even if it is true.
Reply with JSON only: {{"sentences": [{{"sentence": "...", "on_topic": true}}]}}

QUESTION: {question}

ANSWER:
{answer}"""


def call_json(prompt, retries=4):
    key = hashlib.sha256(f"{JUDGE_MODEL}\n{prompt}".encode("utf-8")).hexdigest()
    path = CACHE / f"judge_{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")), True
    for attempt in range(retries):
        try:
            r = client.models.generate_content(
                model=JUDGE_MODEL, contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"),
            )
            text = re.sub(r"^```(?:json)?|```$", "", (r.text or "").strip()).strip()
            data = json.loads(text)
            CACHE.mkdir(exist_ok=True)
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            return data, False
        except Exception as e:
            if attempt == retries - 1:
                raise
            wait = 5 * 2**attempt
            print(f"[judge] error ({type(e).__name__}: {str(e)[:150]}), retrying in {wait}s")
            time.sleep(wait)


done = set()
if OUT.exists():
    done = {(r["id"], r["variant"]) for r in map(json.loads, open(OUT, encoding="utf-8"))}

rows = [json.loads(l) for l in open(IN, encoding="utf-8") if l.strip()]
with open(OUT, "a", encoding="utf-8") as f:
    for r in rows:
        if (r["id"], r["variant"]) in done or not r["answerable"] or r["answer"].startswith(NOT_FOUND):
            continue
        if ONLY and r["id"] not in ONLY:
            continue
        ctx = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(r["contexts"], 1))
        fa, c1 = call_json(FAITH.format(context=ctx, answer=r["answer"]))
        if not c1:
            time.sleep(PAUSE)
        re_, c2 = call_json(RELEV.format(question=r["question"], answer=r["answer"]))
        if not c2:
            time.sleep(PAUSE)
        claims = fa.get("claims", [])
        sents = re_.get("sentences", [])
        relev = sum(bool(x.get("on_topic")) for x in sents) / len(sents) if sents else None
        faith = sum(bool(c.get("supported")) for c in claims) / len(claims) if claims else None
        f.write(json.dumps({
            "id": r["id"], "variant": r["variant"], "faithfulness": faith,
            "relevancy": relev, "sentences": sents,
            "claims": claims, "judge_model": JUDGE_MODEL,
        }, ensure_ascii=False) + "\n")
        f.flush()
        print(r["variant"], r["id"], "faith", faith, "relev", relev)
