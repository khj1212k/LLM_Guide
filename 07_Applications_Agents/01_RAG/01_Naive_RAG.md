[< 상위 폴더로 이동](README.md)

# RAG (Retrieval-Augmented Generation)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**RAG**는 LLM의 두 가지 핵심 문제인 **환각(Hallucination)**과 **지식 단절(Knowledge Cutoff)**을 해결하기 위해, 생성 전에 **외부 지식(Knowledge Base)을 검색**하여 프롬프트에 주입하는 기법입니다.

### 주요 특징 (Key Characteristics)

- **Grounded Generation**: 모델이 단순히 알고 있는 것을 말하는 게 아니라, **검증 가능한 출처**에 기반하여 답변합니다.
- **최신 정보**: 학습되지 않은 최신 문서(뉴스, 사내 문서)도 검색만 되면 답변에 활용할 수 있습니다.

---

## 2. 작동 원리 (Operating Principle)

### Naive RAG Pipeline

1.  **Indexing (오프라인)**:

    - 문서들을 작은 청크(Chunk)로 분할.
    - 각 청크를 임베딩 모델로 벡터로 변환.
    - 벡터 데이터베이스(Vector DB: Chroma, Pinecone, FAISS)에 저장.

2.  **Retrieval (온라인)**:

    - 사용자 질문(Query)도 동일한 임베딩 모델로 벡터 변환.
    - 벡터 DB에서 쿼리 벡터와 **가장 유사한 K개의 청크**를 검색 (Semantic Search).

3.  **Generation (온라인)**:
    - 검색된 청크들을 LLM의 프롬프트 컨텍스트에 붙여넣기.
    - LLM에: "다음 맥락을 참고하여 답변하세요: [검색된 문서] \n\n 질문: [사용자 질문]".

---

## 3. 시각적 다이어그램

```mermaid
graph LR
    Query[User Query] --> Embed1[Embedding Model]
    Embed1 --> Search[Semantic Search]

    subgraph "Knowledge Base"
    Docs[Documents] --> Chunk[Chunking]
    Chunk --> Embed2[Embedding Model]
    Embed2 --> VectorDB[(Vector DB)]
    end

    VectorDB <--> Search
    Search --> Context[Retrieved Chunks]

    Context --> Prompt
    Query --> Prompt
    Prompt --> LLM
    LLM --> Answer[Grounded Answer]
```
