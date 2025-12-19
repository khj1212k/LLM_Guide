[< 상위 폴더로 이동](README.md)

# Advanced RAG (고급 검색 증강 생성)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**Advanced RAG**는 Naive RAG의 한계(낮은 검색 정확도, 답변 품질 저하)를 극복하기 위해, 검색 전/중/후 단계에 다양한 최적화 기법을 적용한 시스템입니다.

---

## 2. 주요 기법

### A. Pre-Retrieval (검색 전)

- **Query Rewriting**: 사용자의 모호한 질문을 검색 엔진이 이해하기 쉬운 형태로 다시 씁니다.
- **HyDE (Hypothetical Document Embeddings)**: LLM이 "가상의 정답"을 먼저 생성하게 하고, 이 가상 정답과 유의미하게 가까운 실제 문서를 검색합니다.

### B. Retrieval (검색 중)

- **Hybrid Search**: 키워드 매칭(BM25)과 의미 기반(Dense Vector) 검색을 섞어서 사용합니다. (Sparse + Dense).

### C. Post-Retrieval (검색 후)

- **Reranking (재순위화)**: 벡터 검색으로 가져온 Top-50개 문서 중, 정밀한 Cross-Encoder 모델을 사용해 진짜 관련 있는 Top-5를 다시 추려냅니다.
- **Summarization**: 검색된 내용이 너무 길면, 요약해서 프롬프트에 넣습니다.

---

## 3. 흐름도

```mermaid
graph TD
    Q[User Query] --> Rewriter[Query Rewriter]
    Rewriter --> Search[Hybrid Search]
    Search --> Candidates[Top 50 Docs]
    Candidates --> Reranker[Re-ranker Model]
    Reranker --> TopDocs[Top 5 Docs]
    TopDocs --> Generator[LLM]
    Generator --> Answer
```
