[< Back to Root](../README.md)

# 01. Pre-Transformer Era & Foundations

Before the dominance of Transformers, NLP relied on statistical methods and Recurrent Neural Networks (RNNs).

## Key Concepts

### 1. Statistical Language Models (N-gram)

- **Concept**: Predict the next word based on the previous $N-1$ words.
- **Limitation**: Unable to capture long-range dependencies due to data sparsity (curse of dimensionality).

### 2. Neural Language Models (RNN, LSTM, GRU)

- **RNN**: Process sequences step-by-step, maintaining a "hidden state" (memory).
- **LSTM/GRU**: Introduced gating mechanisms to solve the **Vanishing Gradient Problem**, allowing for longer context retention.
- **Limitation**: Sequential processing prevents parallelization (slow training) and memory is still limited for very long sequences.

### 3. Word Embeddings (Word2Vec, GloVe)

- **Concept**: Represent words as dense vectors where similar words are close in space (e.g., King - Man + Woman = Queen).
- **Impact**: Allowed neural networks to understand semantic relationships between words.

---

## Evolution Timeline

```mermaid
graph LR
    A[Statistical LM\n(N-gram)] --> B[Word Embeddings\n(Word2Vec, 2013)]
    B --> C[RNN / LSTM\n(Seq2Seq, 2014)]
    C --> D[Attention Mechanism\n(Bahdanau, 2015)]
    D --> E[Transformer\n(2017)]
```
