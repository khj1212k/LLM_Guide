[< 상위 폴더로 이동](README.md)

# Word2Vec (단어 임베딩)

## 1. 상세 설명

### 정의

**Word2Vec**은 Google (Mikolov et al., 2013)이 개발한 기술로, 단어를 고정된 크기의 **밀집 벡터 (Dense Vectors)**로 표현합니다. 이는 "비슷한 문맥에서 나타나는 단어는 비슷한 의미를 가진다"는 **분포 가설 (Distributional Hypothesis)**에 기반하여 **의미적 유사성**을 포착합니다.

### 주요 특징

- **분산 표현 (Distributed Representation)**: 의미가 벡터 차원 전체에 분산되어 저장됩니다.
- **벡터 연산**: 유추 추론을 지원합니다 (예: `King - Man + Woman = Queen`).

---

## 2. 동작 원리

비지도 데이터로 학습된 얕은 신경망을 사용합니다.

### A. 아키텍처

1.  **CBOW (Continuous Bag of Words)**: 주변 문맥 단어들로부터 **중심 단어**를 예측합니다.
2.  **Skip-gram**: 중심 단어가 주어졌을 때 **문맥 단어**를 예측합니다. (빈도가 낮은 단어에 더 유리함).

### B. Skip-gram 목적 함수

단어 시퀀스 $w_1, ..., w_T$에 대해, 평균 로그 확률을 최대화합니다:
$$ J(\theta) = \frac{1}{T} \sum*{t=1}^{T} \sum*{-c \le j \le c, j \ne 0} \log P(w\_{t+j} | w_t) $$
($c$는 윈도우 크기).

Softmax 사용은 계산 비용이 많이 듭니다 ($\sum$이 어휘 크기 $|V|$ 전체에 대해 수행됨). 따라서 **네거티브 샘플링 (Negative Sampling)**을 사용합니다.

### C. 네거티브 샘플링 (Negative Sampling)

전체 어휘에 대해 확률을 예측하는 대신, 이진 분류 문제로 바꿉니다:

- **긍정 쌍 (Positive Pair)**: (현재 단어, 문맥 단어) $\rightarrow$ 라벨 1.
- **부정 쌍 (Negative Pair)**: (현재 단어, 말뭉치에서 무작위 추출한 단어) $\rightarrow$ 라벨 0.
- 계산 비용을 획기적으로 줄입니다 ($|V| \rightarrow K$개의 네거티브 샘플).

---

## 3. 시각화 다이어그램

```mermaid
graph TD
    subgraph "Word2Vec Architectures"
        direction TB

        %% CBOW
        subgraph "CBOW (Context -> Center)"
            direction TB
            Ctx1["Context: 'The'"]
            Ctx2["Context: 'cat'"]
            Ctx3["Context: 'on'"]

            Sum((Sum/Avg))
            CenterPred["Predict Center:<br>'sat'"]

            Ctx1 --> Sum
            Ctx2 --> Sum
            Ctx3 --> Sum
            Sum --> CenterPred
        end

        %% Skip-gram
        subgraph "Skip-gram (Center -> Context)"
            direction TB
            Input["Center Word:<br>'sat'"]

            Out1["Predict: 'The'"]
            Out2["Predict: 'cat'"]
            Out3["Predict: 'on'"]

            Input --> Out1
            Input --> Out2
            Input --> Out3
        end
    end

    %% Styling
    style CenterPred fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style Input fill:#e1bee7,stroke:#8e24aa
```

---

## 4. 구현 코드 (PyTorch)

**Skip-gram with Negative Sampling**의 단순화된 로직.

```python
import torch
import torch.nn as nn

class SkipGramModel(nn.Module):
    def __init__(self, vocab_size, emb_dim):
        super().__init__()
        # 두 개의 임베딩: 타겟 (중심) 및 문맥
        self.target_emb = nn.Embedding(vocab_size, emb_dim)
        self.context_emb = nn.Embedding(vocab_size, emb_dim)

    def forward(self, target, context):
        # target: (Batch,), context: (Batch,)
        u = self.target_emb(target)   # (Batch, Emb)
        v = self.context_emb(context) # (Batch, Emb)

        # 내적 -> 유사도
        score = torch.sum(u * v, dim=1)
        return score

# 손실 함수: Log Sigmoid 공식
def negative_sampling_loss(pos_scores, neg_scores):
    # 긍정 점수 최대화 (-log(sigmoid) 최소화)
    pos_loss = -torch.log(torch.sigmoid(pos_scores)).mean()
    # 부정 점수 최소화 (-log(1 - sigmoid) = -log(sigmoid(-neg)) 최소화)
    neg_loss = -torch.log(torch.sigmoid(-neg_scores)).mean()
    return pos_loss + neg_loss
```

---

## 5. Engineering Insights

### 빈번한 단어의 서브샘플링 (Subsampling)

- "the", "a", "is"와 같은 단어는 너무 자주 등장하며 정보량이 적습니다.
- Word2Vec은 확률 $P(w_i) = 1 - \sqrt{\frac{t}{f(w_i)}}$ ($t \approx 10^{-5}$)로 단어 $w_i$를 제거합니다.

### 네거티브 샘플링 개수 ($K$)

- **작은 데이터셋**: $K$를 크게 (5-20) 잡는 것이 좋습니다.
- **큰 데이터셋**: $K$가 매우 작아도 (2-5) 충분합니다.
