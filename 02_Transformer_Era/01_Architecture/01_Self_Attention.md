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

### A. Scaled Dot-Product Attention (단일 헤드)

어텐션은 **Query(질의), Key(키), Value(값)** 세 가지 벡터를 사용하여 계산됩니다.

$$ Attention(Q, K, V) = \text{softmax} \left( \frac{QK^T}{\sqrt{d_k}} \right) V $$

1.  **유사도 계산 ($QK^T$)**: Query와 Key의 내적을 통해 두 단어 간의 연관성을 구합니다.
    - 차원: $(L, d_k) \times (d_k, L) \rightarrow (L, L)$ (L: 문장 길이)
2.  **스케일링 ($\sqrt{d_k}$)**: $d_k$가 커질수록 내적 값이 커져 Softmax의 기울기가 소실(Vanishing Gradient)되는 것을 막기 위해 나누어줍니다.
3.  **Softmax**: 유사도 점수를 확률 분포(합이 1)로 변환하여 **Attention Weights**를 얻습니다.
4.  **정보 결합 ($AV$)**: 가중치에 따라 Value 벡터들을 가중 합(Weighted Sum)합니다.

### B. Multi-Head Attention (멀티 헤드)

"한 문장을 여러 관점에서 동시에 본다"는 개념입니다. 예를 들어, 헤드 1은 '주어-동사' 관계를, 헤드 2는 '형용사-명사' 관계를 봅니다.

$$ MultiHead(Q, K, V) = Concat(head_1, ..., head_h)W^O $$
$$ \text{where } head_i = Attention(QW_i^Q, KW_i^K, VW_i^V) $$

- 입력을 $h$개의 헤드로 쪼개서(Split) 각각 어텐션을 수행하고, 다시 이어 붙입니다(Concat).
- 마지막에 $W^O$ 행렬을 곱해 원래 차원($d_{model}$)으로 복원합니다.

---

## 3. 흐름 예시 (Flow Example)

### 시나리오: "The animal didn't cross the street because **it** was too tired."

**목표**: 대명사 **"it"**이 무엇을 가리키는지 파악하기.

1.  **입력 임베딩**: "it" $\rightarrow [1.2, -0.5, ...]$ ($d_{model}=512$)
2.  **Q, K, V 생성**: 가중치 행렬 $W^Q, W^K, W^V$를 곱해 벡터 생성.
3.  **Score 계산**:
    - $q_{it} \cdot k_{animal} = 10.5$ (높음)
    - $q_{it} \cdot k_{street} = 0.1$ (낮음)
4.  **Softmax**: $\text{Prob}(animal) = 0.85$, $\text{Prob}(street) = 0.05$.
5.  **Weighted Sum**: $0.85 \times v_{animal} + 0.05 \times v_{street} + ...$
6.  **결과**: "it"의 벡터는 "animal"의 의미(정보)를 강력하게 함유하게 됨.

### 시각적 다이어그램 (Matrix View)

```mermaid
graph TD
    subgraph "Single Head Attention"
    Q[Query (L x d_k)]
    K[Key (L x d_k)]
    V[Value (L x d_k)]

    Q -- "MatMul" --> Score["Scores (Q @ K.T)"]
    K --> Score
    Score -- "Scale & Softmax" --> Attn["Attn Weights (L x L)"]

    Attn --> Out["Output (Attn @ V)"]
    V --> Out
    end

    subgraph "Multi-Head"
    Input --> Split[Split into h Heads]
    Split --> Head1[Head 1]
    Split --> Head2[Head 2 ...]
    Head1 --> Concat
    Head2 --> Concat
    Concat --> Projection["Linear (W^O)"]
    end
```
