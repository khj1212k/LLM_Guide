[< 상위 폴더로 이동](README.md)

# Advanced RAG

## 1. Naive RAG의 한계

Basic RAG 파이프라인은 다음과 같은 문제가 있습니다:

- **청킹 문제**: 답이 두 청크에 걸쳐 있으면 필요한 정보가 누락됨.
- **검색 정확도**: 쿼리와 관련 없는 문서가 검색될 수 있음.
- **환각 미제거**: 검색된 문서와 상관없는 답변을 생성하기도 함.

---

## 2. 개선 기법 (Improvement Techniques)

### A. Query Transformation

- **HyDE (Hypothetical Document Embedding)**: LLM에게 먼저 "가상의 이상적인 답변"을 생성시킨 뒤, 그 답변을 임베딩하여 검색. 쿼리보다 문서와 더 유사한 표현을 얻을 수 있음.
- **Query Rewriting**: 원래 질문을 더 명확하거나 검색에 유리한 형태로 바꿈.

### B. Chunking Strategy

- **Semantic Chunking**: 고정 길이가 아닌, 의미 단위(문단, 섹션)로 분할.
- **Parent-Child Retrieval**: 작은 청크로 검색 후, 상위 문서(Parent)를 함께 가져와 문맥 보존.

### C. Re-ranking & Filtering

- **Cross-Encoder Re-ranker**: 검색된 K개의 문서를 LLM 기반 모델로 다시 평가하여 가장 관련 있는 것만 선별. (Cohere Rerank, BGE Reranker 등).

### D. Agentic RAG

- **Corrective RAG (CRAG)**: 검색된 문서가 질문과 관련 없으면, Web Search나 다른 DB로 폴백(Fallback)하는 자가 수정 기능.
- **Self-RAG**: LLM이 스스로 "더 검색이 필요한가?", "검색 결과가 적절한가?"를 판단하는 반성(Reflection) 토큰을 생성.

---

## 3. 시각적 다이어그램 (Agentic RAG)

```mermaid
graph TD
    Query --> Retriever[Initial Retrieval]
    Retriever --> Docs[Retrieved Docs]

    Docs --> Grader{Relevance Check}
    Grader -- Relevant --> Generator[Generate Answer]
    Grader -- Not Relevant --> Rewrite[Query Rewrite]
    Rewrite --> WebSearch[Web Search]
    WebSearch --> Generator

    Generator --> Checker{Hallucination Check}
    Checker -- Grounded --> Output[Final Answer]
    Checker -- Not Grounded --> Rewrite
```
