[< 상위 폴더로 이동](README.md)

# 순환 신경망 (RNN & LSTM)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**RNN (Recurrent Neural Network)**은 시퀀스(Sequence) 데이터를 처리하기 위해 고안된 신경망으로, 이전 단계의 출력이 현재 단계의 입력으로 다시 들어가는 '순환' 구조를 가집니다. **LSTM (Long Short-Term Memory)**은 RNN의 단점인 장기 의존성 문제를 해결하기 위해 '게이트(Gate)' 메커니즘을 도입한 개선된 모델입니다.

### 역사 (History)

- **RNN**: 1980년대 등장했으나 학습의 어려움으로 주목받지 못함.
- **LSTM**: Hochreiter & Schmidhuber (1997) 제안. 2010년대 초반 딥러닝 붐과 함께 NLP의 표준이 됨.
- **GRU**: 조경현 교수 (2014) 등이 제안한 LSTM의 경량화 버전.

### 주요 특징 (Key Characteristics)

- **순차 처리 (Sequential Processing)**: 단어를 한 번에 하나씩 순서대로 읽습니다. (인간의 독서 방식과 유사).
- **가변 길이 입력**: 입력 문장의 길이가 달라도 처리가 가능합니다.
- **한계점**:
  - **기울기 소실 (Vanishing Gradient)**: 문장이 길어지면 앞쪽의 정보가 뒤쪽까지 전달되지 않음 (RNN).
  - **병렬화 불가**: 이전 타임스텝 계산이 끝나야 다음을 계산할 수 있어 학습 속도가 느림 (Transformer의 등장 배경).

---

## 2. 작동 원리 (Operating Principle)

### A. RNN (Vanila)

$$ h*t = \tanh(W_h h*{t-1} + W_x x_t + b) $$

- $h_t$: 현재의 은닉 상태 (Hidden State). 일종의 '기억'.
- $x_t$: 현재 입력 단어.

### B. LSTM (Long Short-Term Memory)

LSTM은 **Cell State ($C_t$)**라는 고속도로를 뚫어 정보가 막힘없이 흐르게 합니다. 이를 조절하기 위해 3개의 게이트를 사용합니다:

1.  **Forget Gate**: 과거 정보를 얼마나 잊을지 결정.
2.  **Input Gate**: 현재 정보를 얼마나 저장할지 결정.
3.  **Output Gate**: 어떤 정보를 다음 은닉 상태로 내보낼지 결정.

---

## 3. 흐름 예시 (Flow Example)

### 시나리오: 다음 단어 예측

문장: "The sky is blue"

### 타임스텝별 처리 흐름

1.  **Time 1**:

    - 입력: "The" ($x_1$)
    - 은닉 상태 UPDATE: $h_1 = f(x_1, h_0)$
    - 정보: "문장이 시작됨, 관사 The 등장"

2.  **Time 2**:

    - 입력: "sky" ($x_2$)
    - 은닉 상태 UPDATE: $h_2 = f(x_2, h_1)$
    - 정보: "주어는 sky(하늘)"

3.  **Time 3**:

    - 입력: "is" ($x_3$)
    - 은닉 상태 UPDATE: $h_3 = f(x_3, h_2)$
    - 정보: "하늘은 ... 상태이다"

4.  **Time 4 (예측)**:
    - 입력: "blue" ($x_4$) 혹은 $h_3$를 바탕으로 예측.
    - 출력: $h_3$ $\to$ Softmax $\to$ "blue" 확률 높음.

### 시각적 다이어그램

```mermaid
graph LR
    subgraph "Time t-1"
    X_prev[Input: 'The'] --> RNN_prev[RNN Cell]
    H_prev_prev[h_0] --> RNN_prev
    RNN_prev --> H_prev[h_1]
    end

    subgraph "Time t"
    X_curr[Input: 'sky'] --> RNN_curr[RNN Cell]
    H_prev --> RNN_curr
    RNN_curr --> H_curr[h_2]
    end

    subgraph "Time t+1"
    X_next[Input: 'is'] --> RNN_next[RNN Cell]
    H_curr --> RNN_next
    RNN_next --> Output[Predict: 'blue']
    end
```
