[< Back to Root](../README.md)

# 07. Applications & Agents

LLMs are not just chatbots; they are the kernel of a new operating system.

## 1. RAG (Retrieval-Augmented Generation)

- **Problem**: LLMs have hallucinations and outdated knowledge cutoff.
- **Solution**:
  1.  **Retrieve**: Search widespread knowledge base (vector DB) for relevant documents.
  2.  **Augment**: Paste these documents into the prompt context.
  3.  **Generate**: Ask the LLM to answer using _only_ the provided context.

## 2. Agentic Workflows

- **Definition**: An Agent is an LLM that can **use tools** to interact with the world to solve goals.
- **ReAct (Reason + Act)**:
  - _Thought_: "I need to check the weather."
  - _Action_: `get_weather(city="Seoul")`
  - _Observation_: "25°C, Sunny"
  - _Response_: "It is sunny in Seoul today."

## 3. Tool Use & Function Calling

- Modern models (GPT-4, Claude) are fine-tuned to output structured JSON calls when they need to invoke a function, acting as an API router.

---

## RAG Flow

```mermaid
graph LR
    Query[User Query] --> Embed[Embedding Model]
    Embed --> Search[Vector Semantic Search]

    subgraph "Knowledge Base"
    Docs[Documents] --> VectorDB[Vector DB]
    end

    Search <--> VectorDB
    Search --> Context[Retrieved Context]

    Context --> Prompt
    Query --> Prompt

    Prompt --> LLM
    LLM --> Answer
```
