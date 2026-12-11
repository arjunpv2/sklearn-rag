import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHROMA_PATH = "chroma_db"
PROCESSED = Path("data/processed")
STRATEGIES = ["fixed", "header"]


def load_chunks(strategy):
    with (PROCESSED / f"chunks_{strategy}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    model = SentenceTransformer(MODEL_NAME)
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    for strategy in STRATEGIES:
        chunks = load_chunks(strategy)
        texts = [c["text"] for c in chunks]
        # The model silently cuts off anything past its token limit, so count how many chunks are affected
        n_long = sum(len(model.tokenizer(t)["input_ids"]) > model.max_seq_length for t in texts)
        print(f"{strategy}: {len(chunks)} chunks, {n_long} over {model.max_seq_length} tokens (truncated when embedded)")

        embeddings = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)

        try:
            client.delete_collection(strategy)  # rebuild from scratch every run
        except Exception:
            pass
        col = client.create_collection(strategy, metadata={"hnsw:space": "cosine"})
        for i in range(0, len(chunks), 256):
            batch = chunks[i:i + 256]
            col.add(
                ids=[c["chunk_id"] for c in batch],
                documents=[c["text"] for c in batch],
                embeddings=embeddings[i:i + 256].tolist(),
                metadatas=[
                    {"page": c["page"], "section_title": c["section_title"], "strategy": c["strategy"]}
                    for c in batch
                ],
            )
        print(f"  stored {col.count()} chunks in collection '{strategy}'\n")


if __name__ == "__main__":
    main()