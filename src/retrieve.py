import chromadb
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHROMA_PATH = "chroma_db"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# variant name (from CONTRACT.md) -> ChromaDB collection
DENSE_VARIANTS = {"fixed_dense": "fixed", "header_dense": "header"}

_model = None
_client = None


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


def retrieve(query, variant, k=5):
    if variant in DENSE_VARIANTS:
        return dense_search(query, DENSE_VARIANTS[variant], k)
    raise NotImplementedError(f"variant '{variant}' is not built yet")
