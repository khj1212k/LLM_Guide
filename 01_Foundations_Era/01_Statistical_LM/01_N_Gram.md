[< 상위 폴더로 이동](README.md)

# N-Gram 언어 모델 (N-Gram Language Model)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**N-Gram 모델**은 텍스트에서 $N$개의 연속된 단어 시퀀스의 등장 확률을 기반으로 다음 단어를 예측하는 확률적 언어 모델입니다. "이전 $N-1$개의 단어가 주어졌을 때, 현재 단어가 나타날 확률"을 계산합니다.

### 역사 (History)

- **기원**: 클로드 섀넌(Claude Shannon)의 정보 이론 연구에서 시작되었습니다.
- **활용**: 딥러닝 이전에는 음성 인식, 기계 번역, 맞춤법 검사 등 NLP의 핵심 알고리즘으로 사용되었습니다.

### 주요 특징 (Key Characteristics)

- **마르코프 가정 (Markov Assumption)**: 현재 단어의 확률은 오직 바로 앞의 $N-1$개 단어에만 의존한다고 가정합니다.
- **단순성**: 빈도수(Count)만 세면 되므로 구현이 매우 간단하고 직관적입니다.
- **장점**:
  - 학습 속도가 매우 빠릅니다.
  - 작은 데이터셋에서도 동작합니다.
- **단점**:
  - **데이터 희소성 (Sparsity)**: 학습 데이터에 없는 N-gram은 확률이 0이 됩니다 (이를 해결하기 위해 Smoothing 기법 사용).
  - **긴 문맥 파악 불가**: $N$이 커지면 기하급수적으로 많은 데이터가 필요하므로, 보통 $N=3, 4$ 정도만 사용 가능합니다.

---

## 2. 작동 원리 (Operating Principle)

### A. 확률 계산 (MLE)

최대 우도 추정(Maximum Likelihood Estimation)을 사용하여 확률을 계산합니다.

$$ P(w*n | w*{n-N+1}^{n-1}) = \frac{\text{Count}(w*{n-N+1}^{n-1}, w_n)}{\text{Count}(w*{n-N+1}^{n-1})} $$

- 분자: $N$개의 단어 뭉치가 등장한 횟수
- 분모: 앞의 $N-1$개 단어 뭉치가 등장한 횟수

### B. 처리 과정

1.  **Corpus 준비**: 대량의 텍스트 데이터.
2.  **Tokenization**: 단어 단위로 분리.
3.  **Counting**: 모든 가능한 N-gram의 빈도수 계산.
4.  **Prediction**: 주어 진 문맥 뒤에 올 단어들의 확률을 비교하여 가장 높은 것을 선택.

---

## 3. 흐름 예시 (Flow Example)

### 시나리오: Trigram (N=3)

문장: "I love natural language processing"
목표: "I love" 뒤에 올 단어 예측.

### 데이터셋 가정

- "I love apple": 10번
- "I love natural": 5번
- "I love coding": 3번
- "I love": 총 20번 등장

### 계산 과정

1.  **입력 (Context)**: "I love" ($w_1, w_2$)
2.  **후보 단어 확률**:
    - $P(\text{apple} | \text{I love}) = 10 / 20 = 0.5$
    - $P(\text{natural} | \text{I love}) = 5 / 20 = 0.25$
    - $P(\text{coding} | \text{I love}) = 3 / 20 = 0.15$
3.  **결과**: 가장 확률이 높은 "apple" 예측.

_(실제로는 문맥에 따라 natural이 와야 하지만, 통계 기반이라 빈도수에 의존함)_

### 시각적 다이어그램

```mermaid
graph LR
    subgraph "Training Phase"
    Text[Corpus] --> Tokenizer
    Tokenizer --> Counter[Count N-Grams]
    Counter --> ProbTable[Probability Table]
    end

    subgraph "Inference Phase"
    Context["Context: 'I love '"] --> Lookup
    ProbTable --> Lookup[Look up Bigrams starting with 'I love']
    Lookup --> Calculate[Calc Probabilities]
    Calculate --> NextWord["Predictions:\napple (0.5)\nnatural (0.25)"]
    end
```
