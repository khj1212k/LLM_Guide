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

```mermaid
graph LR
    subgraph "Time t-1"
    X_prev[Input] --> RNN_prev[LSTM Cell]
    C_prev[Cell State t-1] --> RNN_prev
    H_prev[Hidden t-1] --> RNN_prev
    end

    subgraph "Time t"
    X_curr[Input x_t] --> RNN_curr[LSTM Cell]
    RNN_prev -- C_t --> RNN_curr
    RNN_prev -- h_t --> RNN_curr
    end

    subgraph "Inside LSTM Cell"
    Gates[Forget/Input/Output Gates]
    Update[Update Cell State]
    end

    RNN_curr --> Output[Output h_t]
```
