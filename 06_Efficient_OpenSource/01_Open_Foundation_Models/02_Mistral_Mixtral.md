[< Go to Parent](README.md)

# Mistral & Mixtral (Mistral AI)

## 1. Detailed Description

### Definition

**Mistral AI** is a French AI startup focusing on efficiency. Their models, **Mistral 7B** and **Mixtral 8x7B**, punch far above their weight class.

---

## 2. MoE (Mixture of Experts) Principle

**Mixtral 8x7B** uses a **Sparse Mixture of Experts (SMoE)** architecture.

### A. Router (Gating Network)

For every token, a valid "Router" selects the **Top-2** most relevant experts out of 8.
$$ G(x) = \text{Softmax}(\text{TopK}(x \cdot W_g, k=2)) $$

### B. Sparse Activation

Only the elected experts compute the output.
$$ y = \sum\_{i \in TopK} G(x)\_i E_i(x) $$

- **Total Params**: 47B.
- **Active Params**: 13B per token.
- **Result**: Inference speed of a 13B model, knowledge capacity of a 47B model.

---

## 3. Sliding Window Attention (SWA)

Used in Mistral 7B to handle long context with limited compute.

- The model attends only to the last $W$ tokens (Window).
- Deeper layers have a larger "effective receptive field" because information propagates through the layers ($W \times L$).

```mermaid
graph LR
    Input[Token t] --> Router[Gating Router]

    subgraph "Experts Layer"
    E1[Expert 1: Math]
    E2[Expert 2: Code]
    E3[Expert 3: History]
    E8[...]
    end

    Router -- "Prob 0.8" --> E2
    Router -- "Prob 0.2" --> E1

    E2 --> WeightedSum
    E1 --> WeightedSum
    WeightedSum --> Output
```
