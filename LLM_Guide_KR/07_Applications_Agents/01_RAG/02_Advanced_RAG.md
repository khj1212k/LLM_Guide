[< 상위 폴더로 이동](README.md)

# Advanced RAG (고급 검색 증강 생성)

## 1. 상세 설명

### 정의

**Advanced RAG**는 Naive RAG의 한계(낮은 정밀도, 열악한 문맥 처리)를 극복하기 위해 검색 전, 중, 후에 최적화 모듈을 도입하는 것입니다.

---

## 2. 핵심 모듈

### A. 하이브리드 검색 (검색 전 / 검색)

**키워드 검색 (BM25)**과 **의미론적 검색 (Vector)**의 장점을 결합합니다.

- **BM25**: 정확한 일치(이름, 제품 코드)에 강합니다.
- **Vector**: 개념적 매칭에 강합니다.
- **알고리즘**: **RRF (Reciprocal Rank Fusion)**가 두 순위 목록을 결합합니다.
  $$ \text{RRF score}(d) = \sum \frac{1}{k + rank(d)} $$

### B. 리랭킹 (검색 후)

속도와 정확성을 위한 2단계 프로세스입니다.

1.  **검색**: 빠른 Bi-Encoder(벡터 검색)를 사용하여 50개의 후보를 가져옵니다.
2.  **리랭킹**: 매우 정확한 **Cross-Encoder**(질의와 문서를 함께 보는 BERT 유사 모델)를 사용하여 50개 후보의 점수를 매기고 다시 정렬합니다. 상위 5개를 선택합니다.

### C. 질의 변환 (Query Transformation)

- **다중 질의 (Multi-Query)**: 사용자의 질의를 3-5개의 변형으로 확장하여 다양한 검색 각도를 커버합니다.
- **HyDE (가상 문서 임베딩)**: 가짜 "이상적인 답변"을 생성하고, 그 답변과 유사한 문서를 검색합니다.

---

## 3. 비교

| 단계       | Naive RAG     | Advanced RAG                   |
| :--------- | :------------ | :----------------------------- |
| **검색**   | 벡터 전용     | **하이브리드 (BM25 + Vector)** |
| **필터링** | 상위 K개 점수 | **Cross-Encoder 리랭킹**       |
| **문맥**   | 원본 청크     | **부모 문서 / 요약**           |

### 시각화 다이어그램

```mermaid
graph TD
    Query[사용자 질의] --> Transform[질의 변환<br>(다중 질의/HyDE)]
    Transform --> HybridSearch
    subgraph HybridSearch [하이브리드 검색]
        BM25[키워드 검색 (BM25)]
        Vector[벡터 검색]
        BM25 --> RRF[RRF (순위 결합)]
        Vector --> RRF
    end
    RRF --> Candidates[상위 50개 후보]
    Candidates --> Rerank[Cross-Encoder 리랭킹]
    Rerank --> TopN[상위 5개 최종 문맥]
    TopN --> LLM[LLM 생성]
```

---

## 4. 구현 로직

하이브리드 검색에 사용되는 **RRF (Reciprocal Rank Fusion)** 로직.

```python
def reciprocal_rank_fusion(list_bm25, list_vector, k=60):
    """
    두 개의 순위 목록(BM25 및 벡터 검색)을 결합합니다.
    """
    scores = {}

    # BM25 목록 처리
    for rank, doc_id in enumerate(list_bm25):
        if doc_id not in scores: scores[doc_id] = 0
        scores[doc_id] += 1 / (k + rank)

    # 벡터 목록 처리
    for rank, doc_id in enumerate(list_vector):
        if doc_id not in scores: scores[doc_id] = 0
        scores[doc_id] += 1 / (k + rank)

    # 누적 점수로 정렬
    sorted_docs = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return sorted_docs
```

---

## 5. Engineering Insights

### Bi-Encoder vs Cross-Encoder

- **Bi-Encoder (벡터 DB)**: 빠름 ($O(N)$ 내적). 질의와 문서의 벡터를 독립적으로 계산합니다. "상호작용"에 대한 이해가 부족합니다.
- **Cross-Encoder (리랭커)**: 느림 ($O(N)$ 추론 패스). `[CLS] 질의 [SEP] 문서`를 입력으로 받습니다. 매우 정확하지만 연산량이 많습니다.
- **파이프라인**: Bi-Encoder로 상위 50개 후보를 가져온 후, Cross-Encoder로 상위 5개를 리랭킹하는 방식을 사용하십시오.

### HyDE의 현실

- **장점**: 어휘가 일치하지 않는 제로 샷 검색(예: 전문 용어가 없는 일반인 질의)에 매우 좋습니다.
- **단점**: 지연 시간이 2배가 됩니다(1 LLM 생성 + 1 검색 + 1 LLM 최종 답변). 또한 가상 문서가 환각일 경우 검색이 완전히 실패합니다.
