[< 상위 폴더로 이동](README.md)

# 순환 신경망 (RNN & LSTM)

## 1. 상세 설명

### 정의

**RNN (Recurrent Neural Network)**은 이전 단계의 출력이 현재 단계의 입력으로 다시 들어가는(Recurrence) 시퀀스 데이터용 신경망입니다. **LSTM (Long Short-Term Memory)**은 "게이트(Gate)" 메커니즘을 도입하여 RNN의 기울기 소실(Vanishing Gradient) 문제를 해결하고 장기 의존성을 학습할 수 있도록 개선한 모델입니다.

### 역사

- **RNN**: 1980년대에 등장했지만 학습 불안정성으로 어려움을 겪었습니다.
- **LSTM**: **Hochreiter & Schmidhuber (1997)**에 의해 제안되었습니다. 2010년대 초반 NLP의 표준이 되었습니다.
- **GRU**: Cho et al. (2014)이 제안한 LSTM의 단순화된 변형입니다.

---

## 2. 동작 원리

### A. 바닐라 RNN

$$ h*t = \tanh(W_h h*{t-1} + W_x x_t + b) $$

- **문제점**: **기울기 소실 (Vanishing Gradient)**. BPTT(Backpropagation Through Time) 동안 기울기가 반복적으로 곱해집니다: $\frac{\partial L}{\partial h_0} = \prod (\text{Jacobian})$. 가중치가 작으면(<1) 기울기가 사라지고, 모델은 초기 입력을 "망각"하게 됩니다.

### B. LSTM 아키텍처 (게이트 메커니즘)

LSTM은 별도의 **셀 상태 ($C_t$)** (정보고속도로)를 유지하고 3개의 게이트를 통해 정보 흐름을 제어합니다:

1.  **망각 게이트 ($f_t$)**: 셀 상태에서 무엇을 삭제할지 결정.
    $$ f*t = \sigma(W_f \cdot [h*{t-1}, x_t] + b_f) $$
2.  **입력 게이트 ($i_t$)**: 어떤 새로운 정보를 저장할지 결정.
    $$ i*t = \sigma(W_i \cdot [h*{t-1}, x*t] + b_i) $$
    $$ \tilde{C}\_t = \tanh(W_C \cdot [h*{t-1}, x_t] + b_C) $$
3.  **셀 업데이트**:
    $$ C*t = f_t \* C*{t-1} + i_t \* \tilde{C}\_t $$
4.  **출력 게이트 ($o_t$)**: 은닉 상태로 무엇을 내보낼지 결정.
    $$ o*t = \sigma(W_o \cdot [h*{t-1}, x_t] + b_o) $$
    $$ h_t = o_t \* \tanh(C_t) $$

---

## 3. 흐름 예시

**문장**: "The sky is blue" ('blue' 예측)

1.  **Time 1 ('The')**: $h_1$은 "문장의 시작"을 인코딩.
2.  **Time 2 ('sky')**: $h_2$는 "주어는 sky"를 인코딩.
3.  **Time 3 ('is')**: $h_3$는 "sky is..."를 인코딩.
4.  **Time 4 (Pred)**: $h_4$는 축적된 문맥 $h_3$를 사용하여 'blue'를 예측.

### 시각화 다이어그램

```mermaid
graph LR
    subgraph "Unrolled RNN Process"
        direction LR

        %% Time Steps
        subgraph "Time t-1"
            X_prev["Input: The"]
            H_prev["Hidden State h_{t-1}<br>(Start)"]
        end

        subgraph "Time t"
            X_curr["Input: sky"]
            RNN_Cell["🔄 RNN/LSTM Cell"]
            H_curr["Hidden State h_t<br>(Subject 'sky')"]
        end

        subgraph "Time t+1"
            X_next["Input: is"]
            H_next["Hidden State h_{t+1}<br>(Context 'sky is')"]
            Pred["Output y: blue"]
        end

        %% Connections
        X_prev --> H_prev
        H_prev --> |"Pass Context"| RNN_Cell
        X_curr --> RNN_Cell
        RNN_Cell --> H_curr
        H_curr --> |"Pass Context"| H_next
        X_next --> H_next
        H_next --> Pred
    end

    subgraph "LSTM Cell Internals"
        direction TB
        Input_Gate["Input Gate i_t"]
        Forget_Gate["Forget Gate f_t"]
        Output_Gate["Output Gate o_t"]
        Cell_State["Cell State C_t<br>(Long-term Memory)"]

        RNN_Cell -.-> Input_Gate
        RNN_Cell -.-> Forget_Gate
        RNN_Cell -.-> Output_Gate

        Input_Gate --> Cell_State
        Forget_Gate --> Cell_State
        Cell_State --> Output_Gate
    end

    %% Styling
    style RNN_Cell fill:#fff9c4,stroke:#fbc02d
    style H_curr fill:#e1bee7,stroke:#8e24aa
    style Cell_State fill:#ffccbc,stroke:#ff5722
```

---

## 4. 구현 코드 (PyTorch)

`nn.LSTMCell` (수동 루프) vs `nn.LSTM` (최적화된 CUDNN) 이해하기.

```python
import torch
import torch.nn as nn

# 1. 고수준 API (권장)
lstm_layer = nn.LSTM(input_size=10, hidden_size=20, batch_first=True)

# 입력: (Batch, Seq_Len, Feature) -> (1, 5, 10)
x = torch.randn(1, 5, 10)
output, (h_n, c_n) = lstm_layer(x)
print(f"Output shape: {output.shape}") # (1, 5, 20)

# 2. 내부 동작 (개념적 로직)
class NaiveLSTMCell(nn.Module):
    def __init__(self, input_sz, hidden_sz):
        super().__init__()
        self.W = nn.Linear(input_sz + hidden_sz, 4 * hidden_sz) # 4개의 게이트를 하나로 패킹

    def forward(self, x, state):
        h, c = state
        # 입력과 은닉 상태 연결
        combined = torch.cat([x, h], dim=1)
        gates = self.W(combined)

        # 4개의 청크로 분할 (Input, Forget, Cell, Output)
        i, f, g, o = torch.chunk(gates, 4, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)

        # 새로운 셀 상태 & 은닉 상태
        c_new = (f * c) + (i * g)
        h_new = o * torch.tanh(c_new)
        return h_new, c_new
```

---

## 5. Engineering Insights

### 왜 RNN은 학습하기 어려운가?

1.  **기울기 소실 (Vanishing Gradients)**:
    - 시간 축을 따라 기울기를 계산하려면 가중치 행렬 $W$를 반복해서 곱해야 합니다.
    - $W$의 고유값이 1보다 작으면 기울기 $\to 0$ (업데이트 중단).
    - $W$의 고유값이 1보다 크면 기울기 $\to \infty$ (폭주).
2.  **해결책**:
    - **그라디언트 클리핑 (Gradient Clipping)**: `torch.nn.utils.clip_grad_norm_`으로 기울기 폭주 방지.
    - **게이팅 (LSTM/GRU)**: 덧셈 연산 업데이트 ($C_t = f_t C_{t-1} + ...$)가 기울기 "고속도로(superhighway)"를 만듭니다.
