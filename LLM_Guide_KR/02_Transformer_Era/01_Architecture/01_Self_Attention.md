[< 상위 폴더로 이동](README.md)

# 셀프 어텐션 (Self-Attention)

## 1. 상세 설명

### 정의

**셀프 어텐션 (Self-Attention)**은 문장 내의 각 단어와 **다른 모든 단어** 사이의 관계 강도(Attention Score)를 계산하여 문맥을 포착하는 메커니즘입니다. 이는 "트랜스포머 (Transformer)" 아키텍처의 핵심입니다.

### 역사

- **논문**: "Attention Is All You Need" (Vaswani et al., Google, 2017).
- **영향**: 순환 신경망(RNN)을 병렬 처리로 대체하여 대규모 언어 모델(LLM) 시대를 열었습니다.

### 주요 특징

- **Query-Key-Value (Q, K, V)**: 검색 엔진에서 영감을 받았습니다. Query를 Key와 매칭하여 Value를 검색합니다.
- **장기 의존성 (Long-range Dependency)**: 어떤 두 위치 사이의 거리도 항상 1(직접 연결)이므로, RNN의 기울기 소실 문제를 해결합니다.
- **병렬화 (Parallelization)**: 행렬 곱셈을 통해 모든 토큰 상호작용을 동시에 계산합니다.

---

## 2. 동작 원리

### A. 스케일드 닷 프로덕트 어텐션 (Single Head)

어텐션은 세 개의 벡터 **Query, Key, Value**를 사용하여 계산됩니다.

$$ Attention(Q, K, V) = \text{softmax} \left( \frac{QK^T}{\sqrt{d_k}} \right) V $$

1.  **유사도 ($QK^T$)**: Query와 Key의 내적(Dot product)을 통해 관련성을 측정합니다.
    - 차원: $(L, d_k) \times (d_k, L) \rightarrow (L, L)$ ($L$: 시퀀스 길이).
2.  **스케일링 ($\sqrt{d_k}$)**: 내적 값이 너무 커져 Softmax에서 기울기 소실이 발생하는 것을 방지하기 위해 $\sqrt{d_k}$로 나눕니다.
3.  **Softmax**: 점수를 확률 분포(합이 1)로 변환하여 **어텐션 가중치 (Attention Weights)**를 생성합니다.
4.  **가중 합 ($AV$)**: 이 가중치를 기반으로 Value 벡터들을 합칩니다.

### B. 멀티 헤드 어텐션 (Multi-Head Attention)

모델이 서로 다른 위치에 있는 다양한 표현 공간(subspace)의 정보를 동시에 처리합니다.
$$ MultiHead(Q, K, V) = Concat(head_1, ..., head_h)W^O $$
$$ \text{where } head_i = Attention(QW_i^Q, KW_i^K, VW_i^V) $$

- 입력을 $h$개의 헤드로 나누어 병렬로 어텐션을 수행하고, 결과를 연결(Concatenate)합니다.
- 마지막으로 $W^O$를 사용하여 모델 차원 $d_{model}$로 다시 투영합니다.

---

## 3. 흐름 예시

**문장**: "The animal didn't cross the street because **it** was too tired."
**목표**: **"it"**이 무엇을 지칭하는지 해결.

1.  **입력 임베딩**: "it" $\rightarrow [1.2, -0.5, ...]$.
2.  **Q, K, V 생성**: 가중치 행렬 $W^Q, W^K, W^V$를 곱합니다.
3.  **점수 계산**:
    - $q_{it} \cdot k_{animal} = 10.5$ (높은 일치)
    - $q_{it} \cdot k_{street} = 0.1$ (낮은 일치)
4.  **Softmax**: $\text{Prob}(animal) = 0.85$, $\text{Prob}(street) = 0.05$.
5.  **가중 합**: "it"의 출력 벡터는 대부분 "animal" + 약간의 "street"가 섞인 형태가 됩니다.
6.  **결과**: "it"은 문맥적으로 "animal"의 의미를 흡수합니다.

### 시각화 다이어그램 (행렬 뷰)

```mermaid
graph TD
    subgraph "Self-Attention Mechanism"
        direction TB

        %% Inputs
        Input["Input Embedding X<br>(Batch, Seq, Dim)"]

        %% Projections
        subgraph "Linear Projections"
            Input --> WQ["Linear W_Q"]
            Input --> WK["Linear W_K"]
            Input --> WV["Linear W_V"]

            WQ --> Q["Query Q"]
            WK --> K["Key K"]
            WV --> V["Value V"]
        end

        %% Scaled Dot Product
        subgraph "Scaled Dot-Product Attention"
            Q --- MatMul1((MatMul))
            K --- MatMul1

            MatMul1 --> Scale["Scale<br>(1 / √d_k)"]
            Scale --> Softmax["Softmax"]
            Softmax --> AttnWeights["Attention Weights<br>(Probability Map)"]

            AttnWeights --- MatMul2((MatMul))
            V --- MatMul2

            MatMul2 --> Output["Context Vector Z"]
        end

        %% Output Projection
        Output --> WO["Linear Output W_O"]
        WO --> Final["Attn Output"]
    end

    %% Styling
    style Input fill:#e1f5fe,stroke:#0277bd
    style AttnWeights fill:#ffccbc,stroke:#ff5722
    style Final fill:#e8f5e9,stroke:#2e7d32
```

---

## 4. 구현 코드 (PyTorch)

**멀티 헤드 어텐션**의 명확한 구현 (`nn.MultiheadAttention`의 핵심).

```python
import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Q, K, V를 위한 선형 레이어
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        # Q, K, V: (Batch, Heads, Seq_Len, d_k)
        # 1. 행렬 곱 Q * K^T
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 2. 마스크 적용 (선택 사항)
        if mask is not None:
             scores = scores.masked_fill(mask == 0, -1e9)

        # 3. Softmax
        attn_weights = torch.softmax(scores, dim=-1)

        # 4. 행렬 곱 Weights * V
        output = torch.matmul(attn_weights, V)
        return output

    def forward(self, x, mask=None):
        batch_size = x.size(0)

        # 1. 선형 투영
        Q = self.W_q(x) # (B, L, D)
        K = self.W_k(x)
        V = self.W_v(x)

        # 2. 헤드 분할: (B, L, H, d_k) -> (B, H, L, d_k)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # 3. 어텐션
        attn_output = self.scaled_dot_product_attention(Q, K, V, mask)

        # 4. 헤드 연결: (B, H, L, d_k) -> (B, L, D)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        # 5. 출력 투영
        return self.W_o(attn_output)
```

---

## 5. Engineering Insights

### 메모리 복잡도 ($O(L^2)$)

- 어텐션 행렬은 $L \times L$ (시퀀스 길이의 제곱)입니다.
- **영향**:
  - 4k 컨텍스트 $\to$ 16M 요소.
  - 100k 컨텍스트 $\to$ 10B 요소 (OOM 발생!).
- **해결책**: FlashAttention (커널 최적화), Linear Attention, 또는 Sparse Attention.

### 수치적 안정성

- 왜 $\sqrt{d_k}$로 나누는가?
- $d_k$가 크면 내적 값이 커져서 Softmax가 기울기가 매우 작은 영역($\approx 0$)으로 밀려납니다.
- 스케일링은 기울기가 원활하게 흐르도록 보장합니다.
