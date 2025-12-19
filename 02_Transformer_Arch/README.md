[< Back to Root](../README.md)

# 02. The Transformer Revolution

In 2017, Google released the paper **"Attention is All You Need"**, proposing the Transformer architecture. This abandoned recurrence (RNNs) entirely in favor of the **Self-Attention** mechanism.

## Core Components

### 1. Self-Attention

- **Mechanism**: Allows the model to weigh the importance of different words in a sentence relative to each other.
- **Analogy**: When reading the word "bank" in "river bank", the model attends to "river" to understand it's not a financial institution.
- **Formula**:
  $$ Attention(Q, K, V) = softmax(\frac{QK^T}{\sqrt{d_k}})V $$

### 2. Multi-Head Attention

- Running self-attention multiple times in parallel to capture different types of relationships (e.g., one head focuses on syntax, another on semantics).

### 3. Positional Encoding

- Since Transformers effectively see the whole sentence at once (no recurrence), they need explicit information about the order of words.
- **Types**:
  - **Sinusoidal**: Original static encoding.
  - **RoPE (Rotary Positional Embedding)**: Modern standard (used in LLaMA), rotates vectors to encode relative position.

### 4. Feed-Forward Networks & Norms

- **LayerNorm (Pre-Norm)**: Standard stabilizes training.
- **SwiGLU**: Modern activation function (used in LLaMA/PaLM) replacing ReLU.

---

## Architecture Diagram

```mermaid
graph TD
    Input[Input Embeddings] --> Pos[Positional Encoding]
    Pos --> EncBlock[Encoder Block]

    subgraph "Encoder Block"
    MHA[Multi-Head Attention] --> AddNorm1[Add & Norm]
    AddNorm1 --> FFN[Feed Forward]
    FFN --> AddNorm2[Add & Norm]
    end

    EncBlock --> Output[Output Representations]
```
