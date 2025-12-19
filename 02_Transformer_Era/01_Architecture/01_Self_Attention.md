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
