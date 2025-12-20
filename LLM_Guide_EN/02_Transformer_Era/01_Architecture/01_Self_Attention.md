[< Go to Parent](README.md)

# Self-Attention

## 1. Detailed Description

### Definition

**Self-Attention** is a mechanism that computes the relation strength (Attention Score) between each word in a sentence and **every other word** to capture context. It is the core of the "Transformer" architecture.

### History

- **Paper**: "Attention Is All You Need" (Vaswani et al., Google, 2017).
- **Impact**: It replaced RNNs with parallel processing, ushering in the era of Large Language Models (LLMs).

### Key Characteristics

- **Query-Key-Value (Q, K, V)**: Inspired by search engines. It matches a Query against Keys to retrieve Values.
- **Long-range Dependency**: The distance between any two positions is always 1 (Direct Connection), solving the vanishing gradient problem of RNNs.
- **Parallelization**: Computes all token interactions simultaneously via Matrix Multiplication.

---

## 2. Operating Principle

### A. Scaled Dot-Product Attention (Single Head)

Attention is calculated using three vectors: **Query, Key, and Value**.

$$ Attention(Q, K, V) = \text{softmax} \left( \frac{QK^T}{\sqrt{d_k}} \right) V $$

1.  **Similarity ($QK^T$)**: Dot product of Query and Key to measure relevance.
    - Dimensions: $(L, d_k) \times (d_k, L) \rightarrow (L, L)$ ($L$: Sequence Length).
2.  **Scaling ($\sqrt{d_k}$)**: Divided by $\sqrt{d_k}$ to prevent the dot product from growing too large, which would cause vanishing gradients in Softmax.
3.  **Softmax**: Converts scores into a probability distribution (sum to 1), creating **Attention Weights**.
4.  **Weighted Sum ($AV$)**: The Value vectors are aggregated based on these weights.

### B. Multi-Head Attention

The model attends to information from different representation subspaces at different positions.
$$ MultiHead(Q, K, V) = Concat(head_1, ..., head_h)W^O $$
$$ \text{where } head_i = Attention(QW_i^Q, KW_i^K, VW_i^V) $$

- Split the input into $h$ heads, perform attention in parallel, and concatenate the results.
- Finally, project back to the model dimension $d_{model}$ using $W^O$.

---

## 3. Flow Example

**Sentence**: "The animal didn't cross the street because **it** was too tired."
**Goal**: Resolve what **"it"** refers to.

1.  **Input Embedding**: "it" $\rightarrow [1.2, -0.5, ...]$.
2.  **Q, K, V Generation**: Multiply by weight matrices $W^Q, W^K, W^V$.
3.  **Score Calculation**:
    - $q_{it} \cdot k_{animal} = 10.5$ (High match)
    - $q_{it} \cdot k_{street} = 0.1$ (Low match)
4.  **Softmax**: $\text{Prob}(animal) = 0.85$, $\text{Prob}(street) = 0.05$.
5.  **Weighted Sum**: The output vector for "it" becomes a mix of mostly "animal" + a little "street".
6.  **Result**: "it" contextually absorbs the meaning of "animal".

### Visual Diagram (Matrix View)

![Mermaid Diagram](../../../assets/images/mermaid_b1a5a849.png)

---

## 4. Implementation Code (PyTorch)

A clear implementation of **Multi-Head Attention** (the core of `nn.MultiheadAttention`).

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

        # Linear layers for Q, K, V
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        # Q, K, V: (Batch, Heads, Seq_Len, d_k)
        # 1. MatMul Q * K^T
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 2. Apply Mask (optional)
        if mask is not None:
             scores = scores.masked_fill(mask == 0, -1e9)

        # 3. Softmax
        attn_weights = torch.softmax(scores, dim=-1)

        # 4. MatMul Weights * V
        output = torch.matmul(attn_weights, V)
        return output

    def forward(self, x, mask=None):
        batch_size = x.size(0)

        # 1. Linear projections
        Q = self.W_q(x) # (B, L, D)
        K = self.W_k(x)
        V = self.W_v(x)

        # 2. Split heads: (B, L, H, d_k) -> (B, H, L, d_k)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # 3. Attention
        attn_output = self.scaled_dot_product_attention(Q, K, V, mask)

        # 4. Concat heads: (B, H, L, d_k) -> (B, L, D)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        # 5. Output projection
        return self.W_o(attn_output)
```

---

## 5. Engineering Insights

### Memory Complexity ($O(L^2)$)

- The attention matrix is $L \times L$ (Seq Length squared).
- **Impact**:
  - 4k context $\to$ 16M elements.
  - 100k context $\to$ 10B elements (OOM!).
- **Solution**: FlashAttention (kernel optimization), Linear Attention, or Sparse Attention.

### Numerical Stability

- Why divide by $\sqrt{d_k}$?
- If $d_k$ is large, the dot products grow large, pushing softmax into regions with extremely small gradients ($\approx 0$).
- Scaling ensures gradients flow smoothly.
