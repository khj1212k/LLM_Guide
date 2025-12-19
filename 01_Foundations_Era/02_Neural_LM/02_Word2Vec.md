[< Go to Parent](README.md)

# Word2Vec (Word Embeddings)

## 1. Detailed Description

### Definition

**Word2Vec** is a technique created by Google (Mikolov et al., 2013) to represent words as fixed-size **Dense Vectors**. It captures **semantic similarity** based on the Distributional Hypothesis: "words that appear in similar contexts have similar meanings."

### Key Features

- **Distributed Representation**: Semantics are distributed across vector dimensions.
- **Vector Arithmetic**: Supports analogical reasoning (e.g., `King - Man + Woman = Queen`).

---

## 2. Operating Principle

It uses a shallow neural network trained on unsupervised data.

### A. Architectures

1.  **CBOW (Continuous Bag of Words)**: Predicts the **center word** from surrounding context words.
2.  **Skip-gram**: Predicts **context words** given a center word. (Better for infrequent words).

### B. Skip-gram Objective Function

For a sequence of words $w_1, ..., w_T$, we maximize the average log probability:
$$ J(\theta) = \frac{1}{T} \sum*{t=1}^{T} \sum*{-c \le j \le c, j \ne 0} \log P(w\_{t+j} | w_t) $$
($c$ is the window size size).

Using Softmax is computationally expensive ($\sum$ over vocabulary $|V|$). Thus, we use **Negative Sampling**.

### C. Negative Sampling

Instead of predicting probabilities over the entire vocabulary, we turn it into a binary classification problem:

- **Positive Pair**: (Current Word, Context Word) $\rightarrow$ Label 1.
- **Negative Pair**: (Current Word, Random Word form Corpus) $\rightarrow$ Label 0.
- Significantly reduces computational cost ($|V| \rightarrow K$ negative samples).

---

## 3. Visual Diagram

```mermaid
graph TD
    subgraph "Skip-gram Architecture"
    Input[Center Word w_t] --> Embed[Embedding Matrix]
    Embed --> Hidden[Hidden Vector]
    Hidden --> OutputLayer[Output Matrix]

    OutputLayer --> Softmax[Softmax (Approximated)]
    Softmax --> Pred1[Predict w_{t-1}]
    Softmax --> Pred2[Predict w_{t+1}]
    end
```
