[< 상위 폴더로 이동](README.md)

# Naive RAG (검색 증강 생성)

## 1. 상세 설명

### 정의

**RAG (Retrieval-Augmented Generation)**는 LLM에게 "오픈 북(Open Book)" 능력을 제공하는 기술입니다. 외부 벡터 데이터베이스에서 관련 정보를 검색하여 프롬프트에 주입함으로써, 환각(Hallucination)을 줄이고 재학습 없이 비공개 또는 최신 데이터에 접근할 수 있게 합니다.

### 역사

- **논문**: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (Lewis et al., Meta, 2020).
- **표준**: 기업용 LLM 애플리케이션의 표준 아키텍처가 되었습니다.

---

## 2. 단계별 아키텍처

### 1단계: 인덱싱 (청킹 & 임베딩)

문서(PDF, Web)를 **청크 (Chunks)**라고 불리는 더 작은 세그먼트로 나눕니다.

- **고정 크기 청킹**: 문자 수(예: 500자)로 나눕니다. 빠르지만 문장이 끊길 수 있습니다.
- **의미론적 청킹**: 의미 변화를 기준으로 나눕니다. 더 정확하지만 계산 비용이 듭니다.
- **임베딩**: 청크를 벡터로 변환(예: OpenAI text-embedding-ada-002)하여 **벡터 DB** (Pinecone, Milvus)에 저장합니다.

### 2단계: 검색 (Retrieval)

사용자가 질문을 하면:

1.  질문을 벡터로 변환합니다.
2.  **코사인 유사도**를 사용하여 상위 K개($K \approx 3 \sim 5$)의 가장 유사한 청크를 찾습니다.

### 3단계: 생성 (Generation)

프롬프트를 구성합니다:

> "문맥: [검색된 청크들]
> 사용자 질문: [질문]
> 위의 문맥에만 기반하여 질문에 대답하시오."

---

## 3. Naive RAG의 한계

- **낮은 정밀도**: 단순 벡터 검색은 질의 키워드가 의미적으로 일치하지 않으면 엉뚱한 문서를 검색할 수 있습니다.
- **컨텍스트 제한**: 프롬프트에 무한한 문서를 넣을 수 없습니다.
- **중간 소실 (Lost in the Middle)**: LLM은 긴 컨텍스트의 중간에 있는 정보를 종종 무시합니다.

### 시각화 다이어그램

```mermaid
graph TD
    subgraph "Naive RAG Pipeline"
        direction TB

        %% Ingestion
        subgraph "1. Indexing Phase"
            Docs["📄 Documents<br>(PDF, Web)"]
            Chunks["✂️ Text Chunks"]
            EmbModel1["🧠 Embedding Model"]
            VecDB[("🗄️ Vector DB")]

            Docs --> |"Split"| Chunks
            Chunks --> |"Encode"| EmbModel1
            EmbModel1 --> |"Vectors"| VecDB
        end

        %% Retrieval
        subgraph "2. Retrieval Phase"
            UserQ["👤 User Question"]
            EmbModel2["🧠 Embedding Model"]
            QVec["Query Vector"]
            TopK["🔍 Top-K Contexts"]

            UserQ --> EmbModel2
            EmbModel2 --> QVec
            QVec --> |"Similarity Search"| VecDB
            VecDB --> TopK
        end

        %% Generation
        subgraph "3. Generation Phase"
            Prompt["📝 Augmented Prompt<br>(Context + Question)"]
            LLM["🤖 LLM"]
            Answer["💬 Final Answer"]

            TopK --> Prompt
            UserQ --> Prompt
            Prompt --> LLM
            LLM --> Answer
        end
    end

    %% Styling
    style VecDB fill:#e1bee7,stroke:#8e24aa
    style LLM fill:#fff9c4,stroke:#fbc02d
    style TopK fill:#e8f5e9,stroke:#2e7d32
```

---

## 4. 구현 코드 (Python)

최소한의 **LangChain 스타일 검색기** 로직.

```python
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class NaiveRetriever:
    def __init__(self, documents, embedding_model):
        self.documents = documents
        self.embedding_model = embedding_model
        # 문서 임베딩 미리 계산 (인덱싱)
        self.doc_vectors = self.embedding_model.encode(documents)

    def retrieve(self, query, k=3):
        # 1. 질의 임베딩
        query_vec = self.embedding_model.encode([query])

        # 2. 벡터 검색 (코사인 유사도)
        scores = cosine_similarity(query_vec, self.doc_vectors)[0]

        # 3. 상위 K개 인덱스 가져오기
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

### 청킹 전략이 핵심

- **단순 분할**: 500자 단위로 자르는 것은 문장을 반으로 자를 수 있어 보통 실패합니다.
- **RecursiveCharacterTextSplitter**: 표준입니다. `\n\n`, 그 다음 `\n`, 그 다음 공백 ` ` 순으로 분할을 시도하여 의미 단위를 유지합니다.
- **중첩 (Overlap)**: 경계 부분의 문맥을 보존하기 위해 청크 간에 항상 겹침(예: 50 토큰)을 수행하십시오.

### K 결정 (몇 개의 청크?)

- 너무 적음 ($K=1$): 정보를 놓칩니다.
- 너무 많음 ($K=20$): "중간 소실 (Lost in the Middle)" 현상 + 높은 지연 시간 + 높은 비용.
- **최적점 (Sweet Spot)**: 표준 청크(512 토큰)의 경우 보통 $K=3 \sim 5$입니다.
