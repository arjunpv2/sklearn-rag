# Scikit-learn Docs RAG

A retrieval-augmented question-answering system over the scikit-learn 1.8 user guide, built as a controlled benchmark: four retrieval variants, a hand-verified golden set, and an automated harness that measures retrieval quality, answer faithfulness and latency.

**Key result:** header-aware chunking gave most of the gain (MRR 0.634 → 0.802). Hybrid search and cross-encoder reranking added little on this corpus, and reranking was roughly TODOx slower. See [Results](#results) and [Failure analysis](#failure-analysis).

## What it does

Ask a question about scikit-learn. The system retrieves the most relevant documentation sections, passes them to an LLM with a grounded prompt, and returns an answer with citations, or "not found" when the docs don't cover it. The retrieval stage comes in four variants, so each design choice can be measured on its own:

| Variant | Chunking | Retrieval |
| --- | --- | --- |
| `fixed_dense` (baseline) | Fixed-size, structure-blind | Dense |
| `header_dense` | Header-aware (section path kept) | Dense |
| `header_hybrid` | Header-aware | Dense + BM25, fused with RRF |
| `header_hybrid_rerank` | Header-aware | Hybrid top 20, re-scored by a cross-encoder, top 5 |

## Architecture

```mermaid
flowchart LR
  subgraph OFF["Offline: build the index"]
    A["scikit-learn 1.8 HTML docs"] --> B["parse.py<br/>split by headings"]
    B --> C1["Fixed chunker<br/>1000 chars, 150 overlap"]
    B --> C2["Header-aware chunker<br/>section path kept"]
    C1 --> D1[("ChromaDB: fixed")]
    C2 --> D2[("ChromaDB: header")]
    C2 --> E[("BM25 index")]
  end
  subgraph ON["Online: answer a question"]
    Q["Question + variant"] --> API["FastAPI /query"]
    API --> R["retrieve.py"]
    R -->|fixed_dense| D1
    R -->|header_dense| D2
    R -->|header_hybrid| H["Dense + BM25<br/>RRF fusion<br/>50 + 50 candidates"]
    R -->|header_hybrid_rerank| H
    D2 --> H
    E --> H
    H -->|rerank variant, top 20| X["Cross-encoder<br/>keeps top 5"]
    D1 --> T["Top 5 chunks"]
    D2 --> T
    H -->|hybrid variant, top 5| T
    X --> T
    T --> GEN["generate.py<br/>grounded prompt, Gemini,<br/>citation checks"]
    GEN --> ANS["Cited answer or not found"]
  end
  subgraph EV["Evaluation"]
    GOLD["golden.jsonl"] --> M["Recall@5, MRR"]
    GEN --> J["LLM judge:<br/>faithfulness, relevancy"]
  end
```

## How it works

1. **Parsing** (`src/parse.py`). Each HTML page is split by headings (h1 to h4) into sections that carry their full path, such as `11. Common pitfalls > 11.2. Data leakage > 11.2.1. How to avoid data leakage`. Navigation and gallery thumbnails are removed, and tables are flattened row by row with column labels so each row stays answerable.
2. **Chunking** (`src/chunking.py`). Both strategies use the same size limit (1000 characters, 150 overlap) so the comparison tests structure, not chunk length.
   - *Fixed:* each page is cut into chunks with no knowledge of sections (831 chunks).
   - *Header-aware:* one chunk per section, with the section path prepended to the text. Sections over the limit are split, and every piece keeps its path (941 chunks).
3. **Indexing** (`src/index.py`). Chunks are embedded with `BAAI/bge-small-en-v1.5` (cosine similarity) into one ChromaDB collection per strategy. A few chunks (6 fixed, 5 header, under 1%) exceed the model's 512-token limit and are truncated when embedded. BM25 sees their full text.
4. **Retrieval** (`src/retrieve.py`). `retrieve(query, variant, k)` serves all four variants. Hybrid search takes 50 candidates each from dense search and BM25 (`rank_bm25`, with a tokenizer that keeps identifiers like `n_estimators` whole) and merges them with Reciprocal Rank Fusion (k = 60). The rerank variant sends the top 20 fused chunks to `cross-encoder/ms-marco-MiniLM-L-6-v2` and keeps the best 5.
5. **Generation** (`src/generate.py`). A grounded prompt tells the model to answer only from the retrieved chunks, cite them, and say "not found" otherwise. Citations are checked in code and responses are cached.
6. **Evaluation** (`eval/`). A golden set of 30 questions (28 answerable, 2 unanswerable) with exact answer spans copied from the parsed docs. An LLM judge scores faithfulness and answer relevancy.

## Results

**Protocol.** Retrieval metrics use the 28 answerable questions in `eval/golden.jsonl`, with k = 5. A retrieved chunk is a hit if it contains the answer span (whitespace-normalized). Spans are matched on text, never on chunk IDs, so chunkers are comparable. One question is worth 3.6 percentage points, so a one-question difference is within noise.

### Retrieval quality

| Variant | Recall@5 | Hits | MRR |
| --- | :---: | :---: | :---: |
| `fixed_dense` | 0.821 | 23/28 | 0.634 |
| `header_dense` | 0.893 | 25/28 | **0.802** |
| `header_hybrid` | 0.893 | 25/28 | 0.747 |
| `header_hybrid_rerank` | **0.929** | 26/28 | 0.760 |

### Generation quality

Generator: TODO (Gemini model). Judge: TODO (model and implementation), identical for all variants.

| Variant | Faithfulness | Answer relevancy |
| --- | :---: | :---: |
| `fixed_dense` | TODO | TODO |
| `header_dense` | TODO | TODO |
| `header_hybrid` | TODO | TODO |
| `header_hybrid_rerank` | TODO | TODO |

Unanswerable questions (n = 2): correct refusals per variant TODO.

### Latency

CPU only (TODO: CPU model, RAM). Warm queries, TODO questions x 3 repeats per variant, retrieval only (no LLM call).

| Variant | p50 | p95 |
| --- | :---: | :---: |
| `fixed_dense` | TODO ms | TODO ms |
| `header_dense` | TODO ms | TODO ms |
| `header_hybrid` | TODO ms | TODO ms |
| `header_hybrid_rerank` | TODO ms | TODO ms |

### Findings

- **Header-aware chunking drove most of the gain.** MRR rose from 0.634 to 0.802 and hits from 23 to 25 of 28. Nine questions improved and two got worse (sign test p ≈ 0.07: suggestive, not conclusive). It costs nothing at query time because the search path is identical.
- **Hybrid search did not help on this corpus.** Recall@5 is unchanged and MRR is lower (0.747). Three questions improved and four got worse.
- **Reranking recovered one more hit (26/28)**, but its MRR (0.760) stayed below plain `header_dense`, at roughly TODOx the median latency. Against hybrid alone, 7 questions improved and 4 got worse.
- **Treat the top three variants' Recall@5 as a tie.** They differ by one or two questions out of 28.
- **Section-level view.** If a hit is any chunk of the correct section in the top 5 (`analysis/section_level.py`), `header_dense` scores TODO/28, `header_hybrid` TODO/28 and `header_hybrid_rerank` TODO/28.

## Failure analysis

No question was missed by every variant. Misses per variant: `fixed_dense` 5, `header_dense` 3, `header_hybrid` 3, `header_hybrid_rerank` 2 (of 28). Per-question ranks are in [`analysis/ranks.csv`](analysis/ranks.csv) and the full automated report is in [`analysis/failure_report.md`](analysis/failure_report.md).

| Step | Better | Worse | Unchanged |
| --- | :---: | :---: | :---: |
| Header-aware vs fixed (dense) | 9 | 2 | 17 |
| Hybrid vs dense | 3 | 4 | 21 |
| Cross-encoder vs hybrid | 7 | 4 | 17 |

Of the ten questions that ranked worse at some step, four lost their hit entirely, each for a different reason.

### BM25 crowding (q005, hybrid)
*"Why does a multiclass gradient boosting model train more trees than a binary one?"*
- **What happened:** dense ranked the answer chunk 1st. After fusing BM25 it fell to 8th, and three of hybrid's top five were chunks of one histogram-boosting section ("Why it's faster").
- **Likely cause:** BM25 favored a long section whose chunks all match generic query terms ("gradient boosting", "trees"), crowding out the answer.
- **Next step:** test a dense-weighted fusion or per-section deduplication on an expanded golden set. Tuning on these 28 questions would overfit.

### Right section, wrong chunk (q017, q027)
*"What happens inside cross-validation if I give a random forest an integer random_state?"*
- **What happened:** the reranker moved the answer chunk from rank 1 to rank 6, yet the correct section (11.3.2.1 "Estimators") was 3rd in its top 5. The chunk holding the labeled sentence was a different piece of that section. q027 shows the same pattern: the section "Access to nested parameters" was 4th, but the answer chunk ranked 8th.
- **Cause:** long sections are split into several chunks with the same path, and only one contains the answer sentence.
- **Next step:** merge adjacent chunks of the same section before reranking, or score hits at section level.

### Near-duplicate sections (q003, reranker)
*"How can I add more trees to an already fitted gradient boosting model?"*
- **What happened:** the answer section ("Fitting additional weak-learners") dropped from rank 1 to 2 behind the random-forest section "Fitting additional trees".
- **Likely cause:** the question asks about adding "trees", the competing section is titled "Fitting additional trees", and the general-purpose cross-encoder appears to weigh that overlap above the "gradient boosting" qualifier, even though every chunk already begins with its full section path.
- **Next step:** try a different reranker on an expanded golden set.

### Single-span labels under-credit valid evidence (q011, q022)
- **q011** (*"Which clustering algorithm has a MiniBatch variant...?"*): the reranker's top result was the dedicated "Mini Batch K-Means" section, which appears to be a valid source, but the golden span is a row of the overview table in 2.3.1.
- **q022** (*"What is the difference between grid search and randomized search...?"*): all five hybrid results came from the grid-search and randomized-search sections (3.2.1, 3.2.2), but the labeled span sits in the 3.2 intro paragraph, so hybrid is scored as a miss (rank 9).
- **Takeaway:** the strict numbers above are the headline. A later audit will allow multiple valid spans per question across all questions, not only where a variant lost.

## Quickstart

### 1. Install
```bash
git clone https://github.com/arjunpv2/sklearn-rag.git
cd sklearn-rag
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
Create a `.env` file in the project root with the Gemini API key (variable name: TODO). It is gitignored and must never be committed.

### 2. Build the corpus and indexes
```bash
python src/download_docs.py
python src/parse.py
python src/chunking.py
python src/index.py
```
`data/` and `chroma_db/` are generated and not committed. The index build takes a few minutes on CPU.

### 3. Try retrieval
```bash
python -c "from src.retrieve import retrieve; [print(c['section_title']) for c in retrieve('How do I avoid data leakage when scaling features inside cross-validation?', 'header_hybrid_rerank', k=3)]"
```
The four variant names are `fixed_dense`, `header_dense`, `header_hybrid` and `header_hybrid_rerank`.

### 4. Evaluate
```bash
# TODO: exact commands from eval/ (span check, Recall@5 and MRR, generation, judge)
python -m src.benchmark              # latency (p50, p95)
python -m analysis.failure_analysis  # per-question ranks and failure report
python -m analysis.section_level     # section-level hit rate
```

### 5. Run the API
```bash
uvicorn src.api:app --reload
```
```bash
curl -X POST "http://127.0.0.1:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I prevent data leakage during preprocessing?", "variant": "header_hybrid_rerank"}'
```
The response contains the answer, its citations and the retrieved chunks. TODO: confirm field names against `src/api.py`.

## Repository layout

```
src/        download_docs.py, parse.py, chunking.py, index.py, retrieve.py,
            generate.py, benchmark.py, api.py
eval/       golden set, span checker, Recall@5 and MRR, generation and judge scripts
analysis/   failure_analysis.py, section_level.py, failure_report.md, ranks.csv
CONTRACT.md shared schemas and function signatures between the two halves
```

## Reproducibility

| Item | Value |
| --- | --- |
| Corpus | scikit-learn 1.8 user guide (19 pages, listed in `src/download_docs.py`) |
| Chunking | 1000 characters, 150 overlap, same for both strategies |
| Embeddings | `BAAI/bge-small-en-v1.5` (query prefix as recommended by the model card) |
| Sparse retrieval | `rank_bm25` (BM25Okapi) over header chunks |
| Fusion | Reciprocal Rank Fusion, k = 60, 50 candidates per retriever |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2`, top 20 in, top 5 out |
| Generator | TODO (Gemini model name) |
| Judge | TODO (model and implementation) |
| Golden set | `eval/golden.jsonl` as of tag `v0.1` |
| Library versions | TODO (from `pip freeze`: sentence-transformers, chromadb, rank-bm25, torch) |

**Development changes, for transparency.** The chunk size was lowered from 1500 to 1000 characters after a token-limit check found 18% (fixed) and 12% (header) of chunks above the embedder's 512-token limit. The decision was based on truncation counts, not retrieval scores. Tables are flattened row by row after a sample chunk showed the column labels being lost.

## Limitations

- **Small golden set.** 28 answerable questions, so one question is 3.6 points and one-question gaps are noise.
- **Uneven coverage.** Questions touch 8 of the 19 indexed pages, and 9 are on the ensemble page, which has many near-duplicate sections.
- **Single-span labels.** Multi-section questions are scored on one span, and valid alternative sections (q011, q022) are not credited.
- **Easy vocabulary.** Questions were drafted from the docs and share vocabulary with the answers; real users are vaguer.
- **Unanswerable means "not in these pages".** The two unanswerable questions were checked against the indexed pages only.
- **Contamination.** scikit-learn is widely documented and likely appears in LLM training data, which can narrow generation differences between retrieval variants.
- **Latency.** Measured on one CPU-only laptop; absolute numbers will differ elsewhere.

## Roadmap

Expanded golden set (40 to 50 questions, with multi-span labels and the 11 uncovered pages), retrieval regression tests in CI, a local small-model comparison via Ollama, a public demo, and bootstrap confidence intervals.

## Team

A team of two:
- **T1** ([arjunpv2](https://github.com/arjunpv2)): repository, parsing, chunking, indexing, the four retrieval variants, latency benchmark, failure analysis.
- **T2** ([Arj-sun](https://github.com/Arj-sun)): golden set, evaluation, grounded generation and LLM judge, API.

Documentation content is © the scikit-learn developers, BSD 3-Clause.