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

```mermaid
graph LR
    User[User Query] --> Query_Encoder
    Query_Encoder --> Vector_Search

    subgraph "Knowledge Base"
    Docs[PDF / Web] --> Splitter[Chunking]
    Splitter --> Embed_Model
    Embed_Model --> Vector_DB
    end

    Vector_Search <--> Vector_DB
    Vector_Search --> TopK[Top K Docs]

    TopK --> Prompt[Augmented Prompt]
    User --> Prompt
    Prompt --> LLM
    LLM --> Answer
```
