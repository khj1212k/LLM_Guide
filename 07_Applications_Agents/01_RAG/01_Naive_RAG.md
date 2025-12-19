[< 상위 폴더로 이동](README.md)

# RAG (Retrieval-Augmented Generation)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**RAG (검색 증강 생성)**는 LLM에게 "오픈북 시험"을 보게 하는 기술입니다. 모델이 학습하지 않은 최신 정보나 회사 내부의 비공개 데이터를 벡터 DB에서 검색(Retrieval)하여 프롬프트에 제공함으로써, 할루시네이션(거짓 정보 생성)을 줄이고 정확성을 높입니다.

### 역사 (History)

- **논문**: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (Lewis et al., Meta, 2020).
- **영향**: LLM을 재학습시키지 않고도 외부 지식을 주입할 수 있어, 기업용 LLM 서비스 구축의 표준 아키텍처가 되었습니다.

---

## 2. 발전 단계 (Types of RAG)

### A. Naive RAG (기본형)

- **과정**: 문서를 쪼개서(Chunking) 임베딩 $\to$ 벡터 DB 저장 $\to$ 질문과 유사한 청크 검색 $\to$ LLM에게 전달.
- **단점**: 검색된 문서가 부정확하면 답변도 이상해짐. 문맥이 끊길 수 있음.

### B. Advanced RAG (고급형)

- **Pre-Retrieval**: 사용자의 질문을 검색하기 좋게 수정(Query Rewriting)하거나, 하위 질문(Sub-query)으로 쪼갭니다.
- **Post-Retrieval**: 검색된 문서들의 순서를 재배치(Reranking)하거나, 중복을 제거하고 요약합니다.
- **Hybrid Search**: 키워드 검색(BM25)과 벡터 검색(Semantic)을 섞어서 정확도를 높입니다.

### C. GraphRAG (최신형)

- 지식 그래프(Knowledge Graph)를 활용합니다. 단순 유사도가 아니라, 개념 간의 '관계'를 따라가며 정보를 연결합니다. "이 사건의 배후에 있는 인물들의 관계를 설명해" 같은 복합적인 질문에 강력합니다.

---

## 3. 작동 원리 (Operating Principle)

1.  **Indexing**: 문서를 벡터로 변환하여 저장.
2.  **Retrieval**: 사용자 질문 벡터와 가장 가까운(Cosine Similarity) 문서 검색.
3.  **Generation**:
    - Prompt: "다음 참고 문서를 바탕으로 질문에 답해줘: [문서 내용]"
    - LLM: "문서에 따르면..."

### 시각적 다이어그램

```mermaid
graph LR
    User[사용자 질문] --> Query_Encoder
    Query_Encoder --> Vector_Search

    subgraph "Knowledge Base"
    Docs[PDF / Web] --> Splitter
    Splitter --> Embed_Model
    Embed_Model --> Vector_DB
    end

    Vector_Search <--> Vector_DB
    Vector_Search --> TopK[관련 문서 Top K]

    TopK --> Prompt[프롬프트 결합]
    User --> Prompt
    Prompt --> LLM
    LLM --> Answer
```
