[< Go to Parent](README.md)

# Advanced RAG

## 1. Detailed Description

### Definition

**Advanced RAG** introduces optimization modules before, during, and after retrieval to overcome the limitations of Naive RAG (low precision, poor context handling).

---

## 2. Key Modules

### A. Hybrid Search (Pre-Retrieval / Retrieval)

Combines the strengths of **Keyword Search (BM25)** and **Semantic Search (Vector)**.

- **BM25**: Good for exact matches (names, product codes).
- **Vector**: Good for conceptual matching.
- **Algorithm**: **RRF (Reciprocal Rank Fusion)** combines the two rank lists.
  $$ \text{RRF score}(d) = \sum \frac{1}{k + rank(d)} $$

### B. Re-ranking (Post-Retrieval)

Two-stage process for speed and accuracy.

1.  **Retrieval**: Fetch 50 candidates using a fast Bi-Encoder (Vector Search).
2.  **Re-ranking**: Score the 50 candidates using a highly accurate **Cross-Encoder** (BERT-like model that sees Query & Doc together) and re-sort them. Pick Top-5.

### C. Query Transformation

- **Multi-Query**: Expand the user's query into 3-5 variations to cover different search angles.
- **HyDE (Hypothetical Document Embeddings)**: Generate a fake "ideal answer" and search for documents similar to that answer.

---

## 3. Comparison

| Stage         | Naive RAG   | Advanced RAG                    |
| :------------ | :---------- | :------------------------------ |
| **Search**    | Vector Only | **Hybrid (BM25 + Vector)**      |
| **Filtering** | Top-K score | **Cross-Encoder Re-ranking**    |
| **Context**   | Raw Chunks  | **Parent Document / Summaries** |

```mermaid
graph TD
    User[User Query] --> Rewrite[Query Rewriter]
    Rewrite --> Hybrid[Hybrid Search (BM25 + Vector)]

    subgraph "Retrieval Phase"
    Hybrid --> Results[Top 50 Candidates]
    end

    subgraph "Refinement Phase"
    Results --> Rerank[Cross-Encoder Re-ranker]
    Rerank -- "Rescore" --> TopDocs[Top 5 Final Docs]
    end

    TopDocs --> LLM
    LLM --> Answer
```
