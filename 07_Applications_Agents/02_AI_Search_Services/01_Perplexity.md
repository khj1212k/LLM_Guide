[< Go to Parent](README.md)

# Perplexity AI (Conversational Search)

## 1. Detailed Description

### Definition

**Perplexity** is an AI-powered search engine that combines the index of a traditional search engine (like Google/Bing) with the synthesis capabilities of an LLM.

### Key Feature: Citations

Unlike ChatGPT's early versions which hallucinated sources, Perplexity is grounded. It explicitly cites the URL next to every claim (e.g., `[1]`, `[2]`).

---

## 2. Architecture Flow

1.  **Query Processor**: Classifies the intent. Does it need fresh news? Or is it a coding question?
2.  **Search Execution**: Queries multiple search indices (Bing API, Google Custom Search) and acts as a web browser to scrape contents.
3.  **Source Filtering**: Filters out low-quality/SEO-spam sites.
4.  **Answer Synthesis**:
    - **Prompt**: "Based on these search results `[Content1]`, `[Content2]`, answer the question and cite the sources."
    - **LLM**: Generates the answer with citation markers.

---

## 3. Comparison

| Feature    | Google Search         | ChatGPT                  | Perplexity                          |
| :--------- | :-------------------- | :----------------------- | :---------------------------------- |
| **Output** | List of size 10 links | Text (might hallucinate) | **Synthesized Text with Citations** |
| **Speed**  | Fast                  | Fast                     | Slower (Browsing step)              |
| **Trust**  | High (Source visible) | Low (Unknown source)     | **High (Source linked)**            |

```mermaid
graph LR
    User --> Q_Process[Query Processor]
    Q_Process --> Search_API[Bing/Google API]
    Search_API --> Scraper[Web Scraper]
    Scraper --> Content[Cleaned Content]

    Content --> LLM
    LLM --> Response["Answer + Citations [1][2]"]
```
