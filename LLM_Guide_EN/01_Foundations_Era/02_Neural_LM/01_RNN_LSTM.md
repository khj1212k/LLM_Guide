[< Go to Parent](README.md)

# Recurrent Neural Networks (RNN & LSTM)

## 1. Detailed Description

### Definition

**RNN** is a neural network designed for sequence data, where the output of the previous step is fed back as input to the current step (Recurrence). **LSTM (Long Short-Term Memory)** improves upon RNNs by introducing a "Gate" mechanism to solve the vanishing gradient problem, enabling the learning of long-term dependencies.

### History

- **RNN**: Emerged in the 1980s but struggled with training stability.
- **LSTM**: Proposed by **Hochreiter & Schmidhuber (1997)**. Became the standard for NLP in the early 2010s.
- **GRU**: A simplified variant of LSTM proposed by Cho et al. (2014).

---

## 2. Operating Principle

### A. Vanilla RNN

$$ h*t = \tanh(W_h h*{t-1} + W_x x_t + b) $$

- **Issue**: **Vanishing Gradient**. During backpropagation through time (BPTT), gradients are multiplied repeatedly: $\frac{\partial L}{\partial h_0} = \prod (\text{Jacobian})$. If weights are small (<1), the gradient vanishes, and the model "forgets" early inputs.

### B. LSTM Architecture (Gating Mechanism)

LSTM maintains a separate **Cell State ($C_t$)** (information highway) and controls information flow via three gates:

1.  **Forget Gate ($f_t$)**: What to delete from the cell state.
    $$ f*t = \sigma(W_f \cdot [h*{t-1}, x_t] + b_f) $$
2.  **Input Gate ($i_t$)**: What new information to store.
    $$ i*t = \sigma(W_i \cdot [h*{t-1}, x*t] + b_i) $$
    $$ \tilde{C}\_t = \tanh(W_C \cdot [h*{t-1}, x_t] + b_C) $$
3.  **Update Cell**:
    $$ C*t = f_t \* C*{t-1} + i_t \* \tilde{C}\_t $$
4.  **Output Gate ($o_t$)**: What to output as the hidden state.
    $$ o*t = \sigma(W_o \cdot [h*{t-1}, x_t] + b_o) $$
    $$ h_t = o_t \* \tanh(C_t) $$

---

## 3. Flow Example

**Sentence**: "The sky is blue" (Predict 'blue')

1.  **Time 1 ('The')**: $h_1$ encodes "start of sentence".
2.  **Time 2 ('sky')**: $h_2$ encodes "subject is sky".
3.  **Time 3 ('is')**: $h_3$ encodes "sky is...".
4.  **Time 4 (Pred)**: $h_4$ uses the accumulated context $h_3$ to predict 'blue'.

### Visual Diagram

![Mermaid Diagram](../../../assets/images/mermaid_35185588.png)

---

## 4. Implementation Code (PyTorch)

Understanding `nn.LSTMCell` (Manual loop) vs `nn.LSTM` (Optimized CUDNN).

```python
import torch
import torch.nn as nn

# 1. High-level API (Recommended)
lstm_layer = nn.LSTM(input_size=10, hidden_size=20, batch_first=True)

# Input: (Batch, Seq_Len, Feature) -> (1, 5, 10)
x = torch.randn(1, 5, 10)
output, (h_n, c_n) = lstm_layer(x)
print(f"Output shape: {output.shape}") # (1, 5, 20)

# 2. Under the hood (Conceptual Logic)
class NaiveLSTMCell(nn.Module):
    def __init__(self, input_sz, hidden_sz):
        super().__init__()
        self.W = nn.Linear(input_sz + hidden_sz, 4 * hidden_sz) # 4 gates packed

    def forward(self, x, state):
        h, c = state
        # Concatenate input and hidden
        combined = torch.cat([x, h], dim=1)
        gates = self.W(combined)

        # Split into 4 chunks (Input, Forget, Cell, Output)
        i, f, g, o = torch.chunk(gates, 4, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)

        # New Cell State & Hidden State
        c_new = (f * c) + (i * g)
        h_new = o * torch.tanh(c_new)
        return h_new, c_new
```

---

## 5. Engineering Insights

### Why is RNN hard to train?

1.  **Vanishing Gradients**:
    - Computing gradients through time involves repeated multiplication of the weight matrix $W$.
    - If eigenvalues of $W < 1$, gradient $\to 0$ (Weights stop updating).
    - If eigenvalues of $W > 1$, gradient $\to \infty$ (Exploding).
2.  **Solutions**:
    - **Gradient Clipping**: `torch.nn.utils.clip_grad_norm_` to fix exploding gradients.
    - **Gating (LSTM/GRU)**: Additive updates ($C_t = f_t C_{t-1} + ...$) create a gradient "superhighway".
