import json
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHROMA_PATH = "chroma_db"
HEADER_CHUNKS = Path("data/processed/chunks_header.jsonl")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# variant name (from CONTRACT.md) -> ChromaDB collection
DENSE_VARIANTS = {"fixed_dense": "fixed", "header_dense": "header"}

CANDIDATES = 50  # per retriever, before fusion
RERANK_TOP = 20  # fused candidates passed to the cross-encoder
RRF_K = 60

_model = None
_client = None
_bm25 = None
_bm25_chunks = None
_reranker = None


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def _get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=CHROMA_PATH)
    return _client


def _get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_NAME, max_length=512)
    return _reranker


def _tokenize(text):
    # keeps identifiers such as n_estimators and gridsearchcv in one piece
    return re.findall(r"[a-z0-9_]+", text.lower())


def _get_bm25():
    global _bm25, _bm25_chunks
    if _bm25 is None:
        with HEADER_CHUNKS.open(encoding="utf-8") as f:
            _bm25_chunks = [json.loads(line) for line in f]
        _bm25 = BM25Okapi([_tokenize(c["text"]) for c in _bm25_chunks])
    return _bm25, _bm25_chunks


def dense_search(query, collection, k):
    q = _get_model().encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()
    res = _get_client().get_collection(collection).query(query_embeddings=[q], n_results=k)
    chunks = []
    for cid, doc, meta in zip(res["ids"][0], res["documents"][0], res["metadatas"][0]):
        chunks.append({
            "chunk_id": cid,
            "text": doc,
            "page": meta["page"],
            "section_title": meta["section_title"],
            "strategy": meta["strategy"],
        })
    return chunks


def bm25_search(query, k):
    bm25, chunks = _get_bm25()
    scores = bm25.get_scores(_tokenize(query))
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [chunks[i] for i in order if scores[i] > 0]


def rrf_fuse(rankings):
    scores, by_id = {}, {}
    for ranking in rankings:
        for rank, c in enumerate(ranking, start=1):
            by_id[c["chunk_id"]] = c
            scores[c["chunk_id"]] = scores.get(c["chunk_id"], 0.0) + 1.0 / (RRF_K + rank)
    return [by_id[cid] for cid in sorted(scores, key=scores.get, reverse=True)]


def rerank(query, chunks, k):
    if not chunks:
        return []
    scores = _get_reranker().predict([(query, c["text"]) for c in chunks])
    ranked = sorted(zip(scores, chunks), key=lambda pair: pair[0], reverse=True)
    return [{**c, "score": float(s)} for s, c in ranked[:k]]


def retrieve(query, variant, k=5):
    if variant in DENSE_VARIANTS:
        return dense_search(query, DENSE_VARIANTS[variant], k)
    if variant in ("header_hybrid", "header_hybrid_rerank"):
        fused = rrf_fuse([
            dense_search(query, "header", CANDIDATES),
            bm25_search(query, CANDIDATES),
        ])
        if variant == "header_hybrid":
            return fused[:k]
        return rerank(query, fused[:RERANK_TOP], k)
    raise ValueError(f"unknown variant '{variant}'")
