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

![Mermaid Diagram](../../../assets/images/mermaid_b1670adc.png)

---

## 4. Implementation Code (PyTorch)

A simplified **Skip-gram with Negative Sampling** logic.

```python
import torch
import torch.nn as nn

class SkipGramModel(nn.Module):
    def __init__(self, vocab_size, emb_dim):
        super().__init__()
        # Two embeddings: Target (Center) and Context
        self.target_emb = nn.Embedding(vocab_size, emb_dim)
        self.context_emb = nn.Embedding(vocab_size, emb_dim)

    def forward(self, target, context):
        # target: (Batch,), context: (Batch,)
        u = self.target_emb(target)   # (Batch, Emb)
        v = self.context_emb(context) # (Batch, Emb)

        # Dot product -> Similarity
        score = torch.sum(u * v, dim=1)
        return score

# Loss Function: Log Sigmoid formulation
def negative_sampling_loss(pos_scores, neg_scores):
    # Maximize pos_scores (minimize -log(sigmoid))
    pos_loss = -torch.log(torch.sigmoid(pos_scores)).mean()
    # Minimize neg_scores (minimize -log(1 - sigmoid) = -log(sigmoid(-neg)))
    neg_loss = -torch.log(torch.sigmoid(-neg_scores)).mean()
    return pos_loss + neg_loss
```

---

## 5. Engineering Insights

### Subsampling of Frequent Words

- Words like "the", "a", "is" appear too often and carry less information.
- Word2Vec discards word $w_i$ with probability $P(w_i) = 1 - \sqrt{\frac{t}{f(w_i)}}$ ($t \approx 10^{-5}$).

### Negative Sampling Count ($K$)

- **Small Datasets**: Low K (5-20) works better.
- **Large Datasets**: Very small N (2-5) is sufficient.
