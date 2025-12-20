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

![Mermaid Diagram](../../../assets/images/mermaid_1832cf03.png)

---

## 4. Implementation Logic

Logic for **Reciprocal Rank Fusion (RRF)** used in Hybrid Search.

```python
def reciprocal_rank_fusion(list_bm25, list_vector, k=60):
    """
    Combine two ranked lists (BM25 and Vector Search).
    """
    scores = {}

    # Process BM25 list
    for rank, doc_id in enumerate(list_bm25):
        if doc_id not in scores: scores[doc_id] = 0
        scores[doc_id] += 1 / (k + rank)

    # Process Vector list
    for rank, doc_id in enumerate(list_vector):
        if doc_id not in scores: scores[doc_id] = 0
        scores[doc_id] += 1 / (k + rank)

    # Sort by accumulated score
    sorted_docs = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return sorted_docs
```

---

## 5. Engineering Insights

### Bi-Encoder vs Cross-Encoder

- **Bi-Encoder (Vector DB)**: Fast ($O(N)$ dot products). Calculates vector for Query and Doc independently. Lacks "interaction" understanding.
- **Cross-Encoder (Re-ranker)**: Slow ($O(N)$ inference passes). Takes `[CLS] Query [SEP] Doc` as input. Extremely accurate but computationally heavy.
- **Pipeline**: Use Bi-Encoder to fetch Top-50 candidates, then Cross-Encoder to re-rank Top-5.

### HyDE Reality

- **Pro**: Great for zero-shot retrieval where vocabulary doesn't match (e.g., medical query in layman terms).
- **Con**: Doubles latency (1 LLM generation + 1 Retrieval + 1 LLM Final Answer). Also, if the hypothetical document is a hallucination, retrieval completely fails.
