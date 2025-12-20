[< 상위 폴더로 이동](README.md)

# N-Gram 언어 모델 (Language Model)

## 1. 상세 설명

### 정의

**N-Gram 모델**은 이전 $N-1$개 단어의 등장 확률을 기반으로 시퀀스의 다음 단어를 예측하는 확률적 언어 모델입니다. 이는 "이전 $N-1$개의 단어가 주어졌을 때, 현재 단어가 나타날 확률"을 계산합니다.

### 역사

- **기원**: **Claude Shannon (클로드 섀넌)**의 정보 이론 (1948) 연구에 뿌리를 두고 있습니다.
- **활용 사례**: 딥러닝이 등장하기 전, 음성 인식, 기계 번역, 철자 교정의 핵심 알고리즘으로 사용되었습니다.

### 주요 특징

- **마르코프 가정 (Markov Assumption)**: 단어의 등장 확률은 전체 역사가 아닌 **오직 이전 $N-1$개 단어**에만 의존한다고 가정합니다.
- **단순성**: 빈도 계산에만 의존하므로 구현이 매우 간단합니다.
- **한계**:
  - **희소성 (Sparsity)**: 학습 데이터에 등장하지 않은 N-gram은 확률이 0이 됩니다 (스무딩으로 해결).
  - **장기 의존성 (Long-term Dependency)**: 윈도우 크기 $N$을 벗어난 문맥은 포착하지 못합니다.

---

## 2. 동작 원리

### A. 수학적 공식화

문장 $W = w_1, w_2, ..., w_n$의 결합 확률을 **확률의 연쇄 법칙 (Chain Rule)**을 사용하여 계산하는 것이 목표입니다:
$$ P(w*1, ..., w_n) = \prod*{i=1}^{n} P(w*i | w_1, ..., w*{i-1}) $$

**마르코프 가정**을 적용하여 문맥을 $N-1$로 제한함으로써 이를 근사합니다:
$$ P(w*i | w_1, ..., w*{i-1}) \approx P(w*i | w*{i-N+1}, ..., w\_{i-1}) $$

### B. 최대 우도 추정 (MLE)

말뭉치(Corpus)의 등장 횟수를 세어 확률을 추정합니다:
$$ P(w*n | w*{n-N+1}^{n-1}) = \frac{\text{Count}(w*{n-N+1}^{n-1}, w_n)}{\text{Count}(w*{n-N+1}^{n-1})} $$
_(분자: 전체 N-gram의 빈도 / 분모: 문맥 접두사의 빈도)_

---

## 3. 흐름 예시 (Trigram, N=3)

**시나리오**: "I love" 다음에 올 단어 예측.

- **말뭉치 빈도**:
  - "I love apple": 10
  - "I love natural": 5
  - "I love coding": 3
  - "I love": 총 20

**계산**:

1.  $P(\text{apple} | \text{I, love}) = 10 / 20 = 0.5$
2.  $P(\text{natural} | \text{I, love}) = 5 / 20 = 0.25$
3.  $P(\text{coding} | \text{I, love}) = 3 / 20 = 0.15$

**결과**: **"apple"** 예측 (가장 높은 확률).

### 시각화 다이어그램

```mermaid
graph LR
    subgraph "N-Gram Model (Trigram Example)"
        direction LR

        %% Context
        Context["🔍 Context (N-1):<br>'I love'"]

        %% Lookup Process
        subgraph "Probability Lookup Table"
            Candidate1["🍎 'apple': 0.50"]
            Candidate2["🌿 'natural': 0.25"]
            Candidate3["💻 'coding': 0.15"]
        end

        %% Flow
        Context --> |"Lookup P(w|I, love)"| Candidate1
        Context --> Candidate2
        Context --> Candidate3

        %% Prediction
        Candidate1 --> Best["🏆 Best Prediction:<br>'apple'"]

        %% Markov Property Note
        Note["📝 Markov Assumption:<br>Only last 2 words matter.<br>History before 'I' is ignored."]
        Context -.-> Note
    end

    %% Styling
    style Context fill:#e1f5fe,stroke:#0277bd
    style Candidate1 fill:#fff9c4,stroke:#fbc02d,stroke-width:2px
    style Best fill:#e8f5e9,stroke:#2e7d32
    style Note fill:#f5f5f5,stroke:#9e9e9e,stroke-dasharray: 5 5
```

---

## 4. 구현 코드 (Python)

Python `dict`를 사용한 간단한 Bigram (N=2) 모델 구현.

```python
from collections import defaultdict

class BigramModel:
    def __init__(self):
        self.counts = defaultdict(int)
        self.context_counts = defaultdict(int)

    def train(self, corpus):
        # 1. 빈도 계산 (MLE)
        for sentence in corpus:
            tokens = sentence.split()
            for i in range(len(tokens) - 1):
                w_curr, w_next = tokens[i], tokens[i+1]
                self.counts[(w_curr, w_next)] += 1
                self.context_counts[w_curr] += 1

    def predict(self, word):
        # 2. 확률 계산
        candidates = {}
        total = self.context_counts[word]
        if total == 0:
            return None

        for (w_curr, w_next), count in self.counts.items():
            if w_curr == word:
                candidates[w_next] = count / total

        # 가장 확률이 높은 다음 단어 반환
        return max(candidates, key=candidates.get)

# 사용법
data = ["I love apple", "I love natural", "I love coding"]
model = BigramModel()
model.train(data)

print(f"Next word after 'I': {model.predict('I')}")   # 출력: 'love'
print(f"Next word after 'love': {model.predict('love')}") # 출력: 'apple' (가중치 고려 시 10/18)
```

---

## 5. Engineering Insights

### N-Gram은 왜 실패했는가?

1.  **희소성 (0 확률 문제)**:
    - "I love **zebra**"가 학습 데이터에 없으면, $P(\text{zebra}|\text{love}) = 0$이 됩니다.
    - **해결책**: **스무딩 (Smoothing)** 기법 (예: 라플라스 +1, Kneser-Ney)을 사용하여 보지 못한 사건에 작은 빈도를 추가합니다.
2.  **메모리 폭발**:
    - $N$이 증가함에 따라 (Trigram $\to$ 4-gram), 파라미터 공간이 지수적으로 증가합니다 ($|V|^N$).
    - 이로 인해 신경망 이전에는 긴 문맥 (예: $N=10$)을 포착하는 것이 불가능했습니다.
