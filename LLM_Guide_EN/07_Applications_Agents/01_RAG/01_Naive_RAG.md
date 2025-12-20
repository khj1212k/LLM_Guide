[< Go to Parent](README.md)

# Naive RAG (Retrieval-Augmented Generation)

## 1. Detailed Description

### Definition

**RAG** is a technique that provides the LLM with an "Open Book" capability. By retrieving relevant information from an external Vector Database and injecting it into the prompt, it reduces hallucinations and enables the model to access private or up-to-date data without retraining.

### History

- **Paper**: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (Lewis et al., Meta, 2020).
- **Standard**: It has become the standard architecture for Enterprise LLM applications.

---

## 2. Step-by-Step Architecture

### Step 1: Indexing (Chunking & Embedding)

Documents (PDF, Web) are split into smaller segments called **Chunks**.

- **Fixed-size Chunking**: Split by character count (e.g., 500 chars). Fast but may break sentences.
- **Semantic Chunking**: Split based on meaning changes. More accurate but computationally expensive.
- **Embedding**: Convert chunks into vectors (e.g., via OpenAI text-embedding-ada-002) and store in a **Vector DB** (Pinecone, Milvus).

### Step 2: Retrieval

When a user asks a question:

1.  Convert question to a vector.
2.  Find Top-K ($K \approx 3~5$) most similar chunks using **Cosine Similarity**.

### Step 3: Generation

Construct a prompt:

> "Context: [Retrieved Chunks]
> User Question: [Question]
> Answer the question based ONLY on the context."

---

## 3. Limitations of Naive RAG

- **Low Precision**: Simple vector search might retrieve irrelevant documents if the query keywords don't match semantically.
- **Context Limit**: Cannot stuff infinite documents into the prompt.
- **Lost in the Middle**: LLMs often ignore information in the middle of a long context.

![Mermaid Diagram](../../../assets/images/mermaid_f2a08431.png)

---

## 4. Implementation Code (Python)

Minimal **LangChain-style Retriever** logic.

```python
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class NaiveRetriever:
    def __init__(self, documents, embedding_model):
        self.documents = documents
        self.embedding_model = embedding_model
        # Pre-compute document embeddings (Indexing)
        self.doc_vectors = self.embedding_model.encode(documents)

    def retrieve(self, query, k=3):
        # 1. Embed Query
        query_vec = self.embedding_model.encode([query])

        # 2. Vector Search (Cosine Similarity)
        scores = cosine_similarity(query_vec, self.doc_vectors)[0]

        # 3. Get Top-K Indices
        top_k_indices = np.argsort(scores)[::-1][:k]

        return [self.documents[i] for i in top_k_indices]

def generate_rag_prompt(query, retriever):
    context_docs = retriever.retrieve(query)
    context_str = "\n".join(context_docs)

    prompt = f"""
    Context:
    {context_str}

    Question: {query}
    Answer based on the context above:
    """
    return prompt
```

---

## 5. Engineering Insights

### Chunking Strategy is Critical

- **Naive Split**: Splitting by 500 characters usually fails because it cuts sentences in half.
- **RecursiveCharacterTextSplitter**: The standard. Tries to split by `\n\n`, then `\n`, then space ` `. Keeps semantic unit intact.
- **Overlap**: Always perform overlap (e.g., 50 tokens) between chunks to preserve context at the boundaries.

### Determining K (How many chunks?)

- Too few ($K=1$): Misses information.
- Too many ($K=20$): "Lost in the Middle" phenomenon (LLM forgets the middle context) + High Latency + High Cost.
- **Sweet Spot**: Usually $K=3 \sim 5$ for standard chunks (512 tokens).
