[< 상위 폴더로 이동](README.md)

# 셀프 어텐션 (Self-Attention)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**셀프 어텐션**은 입력 문장 내의 각 단어가 문장 내의 **다른 모든 단어**들과 맺는 관계의 강도(Attention Score)를 계산하여, 문맥적 의미를 파악하는 메커니즘입니다. "All You Need"는 바로 이 어텐션을 의미합니다.

### 역사 (History)

- **논문**: "Attention Is All You Need" (Vaswani et al., Google, 2017).
- **영향**: RNN의 순차적 처리를 병렬 처리로 대체하여 대규모 언어 모델(LLM)의 시대를 열었습니다.

### 주요 특징 (Key Characteristics)

- **Query-Key-Value (Q, K, V)**: 검색 엔진의 원리를 차용했습니다. Query(검색어)가 Key(색인)와 얼마나 일치하는지 확인하고, 해당 Value(값)를 가져옵니다.
- **장거리 의존성 해결**: 문장의 맨 처음 단어와 맨 마지막 단어 사이의 거리가 1입니다 (Direct Connection). RNN처럼 멀어질수록 정보가 희석되지 않습니다.
- **병렬화 (Parallelization)**: 모든 위치의 단어를 동시에 계산(Matrix Multiplication)할 수 있어 GPU 가속에 최적화되어 있습니다.

---

## 2. 작동 원리 (Operating Principle)

### 수식: Scaled Dot-Product Attention

$$ Attention(Q, K, V) = \text{softmax} \left( \frac{QK^T}{\sqrt{d_k}} \right) V $$

1.  **MatMul (QK^T)**: 모든 쿼리와 키의 내적을 구합니다. (유사도 측정).
2.  **Scale ($\sqrt{d_k}$)**: 차원이 커지면 내적 값이 너무 커져 기울기가 소실되는 것을 방지하기 위해 나누어 줍니다.
3.  **Softmax**: 점수를 확률(0~1, 합 1)로 변환합니다. 이게 '어텐션 가중치'입니다.
4.  **MatMul (x V)**: 가중치에 따라 Value들의 가중 평균을 구합니다.

---

## 3. 흐름 예시 (Flow Example)

### 시나리오: 문맥 파악

문장: "**The animal** didn't cross the **street** because **it** was too tired."

### 목표

Word **"it"**이 가리키는 것이 "animal"인지 "street"인지 알아내기.

### 처리 과정

1.  **Query 생성**: "it"에 대한 Query 벡터 $q_{it}$.
2.  **Key 비교**:
    - $q_{it} \cdot k_{animal}$ (높음: 동물은 피곤할 수 있음)
    - $q_{it} \cdot k_{street}$ (낮음: 길은 피곤하지 않음)
3.  **Score 계산**: Softmax를 거쳐 "animal"에 높은 가중치(예: 0.8), "street"에 낮은 가중치(예: 0.01) 부여.
4.  **Value 합**: "animal"의 정보($v_{animal}$)를 많이 가져와서 "it"의 새로운 표현을 만듦.
5.  **결과**: "it"은 문맥적으로 "animal"의 속성을 가지게 됨.

### 시각적 다이어그램

```mermaid
graph TD
    subgraph Inputs
    X["Inputs (Embeddings)"]
    end

    X --> Q[Linear -> Q]
    X --> K[Linear -> K]
    X --> V[Linear -> V]

    Q & K --> Matmul["MatMul (QK^T)"]
    Matmul --> Scale["Scale"]
    Scale --> Softmax["Softmax"]

    Softmax -- "Attention Weights" --> Matmul2
    V --> Matmul2["MatMul (Weights * V)"]

    Matmul2 --> Output["Output (Contextualized Vector)"]
```
