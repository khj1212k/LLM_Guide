[< 상위 폴더로 이동](README.md)

# Advanced RAG (고급 검색 증강 생성)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**Advanced RAG**는 Naive RAG의 한계(낮은 검색 정확도, 답변 품질 저하)를 극복하기 위해, 검색 전(Pre)-중(Retrieval)-후(Post) 단계에 다양한 최적화 알고리즘을 적용한 시스템입니다.

---

## 2. 주요 아키텍처 (Key Modules)

### A. 하이브리드 검색 (Hybrid Search)

키워드 검색의 정확성과 시맨틱 검색의 맥락 이해력을 결합합니다.

1.  **Spare Search (BM25)**: 정확한 단어 매칭 (TF-IDF 기반). 고유명사 검색에 강함.
2.  **Dense Search (Embedding)**: 의미적 유사성 (Cosine Similarity).

**RRF (Reciprocal Rank Fusion)** 알고리즘으로 두 검색 결과를 합칩니다.
$$ \text{RRF score}(d) = \sum\_{r \in R} \frac{1}{k + rank(d)} $$
(순위가 높을수록 점수가 크게 오르며, 두 검색 방식 모두에서 상위권인 문서가 최종 상위에 랭크됨)

### B. 리랭킹 (Re-ranking)

초기 검색(Retrieval)은 속도를 위해 가벼운 모델(Bi-Encoder)을 쓰지만, **Re-ranking** 단계에서는 무겁지만 정확한 모델(**Cross-Encoder**)을 씁니다.

1.  **Retrieval**: 수백만 개 문서 중 Top 50개 후보 추출 (0.1초).
2.  **Re-ranking**: 질문과 50개 문서 쌍을 심층 분석하여 정확도(Score) 계산 및 재정렬 -> Top 5 추출 (0.5초).

### C. 쿼리 변환 (Query Transformation)

사용자의 질문을 그대로 검색하지 않고, 검색 엔진이 이해하기 쉽게 바꿉니다.

- **Multi-Query**: 하나의 질문을 다양한 관점의 3~4개 질문으로 확장.
- **HyDE (Hypothetical Document Embeddings)**: LLM에게 "가상의 답변"을 먼저 쓰게 하고, 그 답변과 비슷한 진짜 문서를 찾음.

---

## 3. Naive vs Advanced 흐름 비교

| 단계           | Naive RAG          | Advanced RAG                                |
| :------------- | :----------------- | :------------------------------------------ |
| **Indexing**   | 단순 Chunking      | Parent-Child Indexing, Graph Indexing       |
| **Retrieval**  | Vector Search Only | **Hybrid Search (BM25 + Vector)**           |
| **Refinement** | Top-K 바로 주입    | **Cross-Encoder Re-ranking**, Summarization |

```mermaid
graph TD
    User[사용자 질문] --> Rewrite[Query Rewriter]
    Rewrite --> Hybrid[Hybrid Search (BM25 + Vector)]

    subgraph "Retrieval Phase"
    Hybrid --> Results[Top 50 후보 문서]
    end

    subgraph "Refinement Phase"
    Results --> Rerank[Cross-Encoder Re-ranker]
    Rerank -- "정확도 재산정" --> TopDocs[Top 5 최종 문서]
    TopDocs --> Compress[Prompt Compression]
    end

    Compress --> LLM
    LLM --> Answer
```
