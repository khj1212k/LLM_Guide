[< Go to Parent](README.md)

# N-Gram Language Model

## 1. Detailed Description

### Definition

The **N-Gram Model** is a probabilistic language model that predicts the next word in a sequence based on the occurrence probability of the preceding $N-1$ words. It calculates "the probability of the current word appearing given the previous $N-1$ words".

### History

- **Origin**: Rooted in **Claude Shannon**'s work on Information Theory (1948).
- **Use Cases**: Prior to deep learning, it was the core algorithm for Speech Recognition, Machine Translation, and Spelling Correction.

### Key Characteristics

- **Markov Assumption**: It assumes that the probability of a word depends **only** on the previous $N-1$ words, not the entire history.
- **Simplicity**: Implementation is straightforward, relying solely on counting frequencies.
- **Limitations**:
  - **Sparsity**: If an N-gram never appeared in the training data, its probability is 0 (addressed via Smoothing).
  - **Long-term Dependency**: It fails to capture context beyond the window size $N$.

---

## 2. Operating Principle

### A. Mathematical Formulation

The goal is to compute the joint probability of a sentence $W = w_1, w_2, ..., w_n$ using the **Chain Rule of Probability**:
$$ P(w*1, ..., w_n) = \prod*{i=1}^{n} P(w*i | w_1, ..., w*{i-1}) $$

Applying the **Markov Assumption**, we approximate this by limiting the context to $N-1$:
$$ P(w*i | w_1, ..., w*{i-1}) \approx P(w*i | w*{i-N+1}, ..., w\_{i-1}) $$

### B. Maximum Likelihood Estimation (MLE)

We estimate probabilities by counting corpus occurrences:
$$ P(w*n | w*{n-N+1}^{n-1}) = \frac{\text{Count}(w*{n-N+1}^{n-1}, w_n)}{\text{Count}(w*{n-N+1}^{n-1})} $$
_(Numerator: Count of full N-gram / Denominator: Count of context prefix)_

---

## 3. Flow Example (Trigram, N=3)

**Scenario**: Predict the word after "I love".

- **Corpus Counts**:
  - "I love apple": 10
  - "I love natural": 5
  - "I love coding": 3
  - "I love": Total 20

**Calculations**:

1.  $P(\text{apple} | \text{I, love}) = 10 / 20 = 0.5$
2.  $P(\text{natural} | \text{I, love}) = 5 / 20 = 0.25$
3.  $P(\text{coding} | \text{I, love}) = 3 / 20 = 0.15$

**Result**: Predict **"apple"** (highest probability).

### Visual Diagram

```mermaid
graph LR
    subgraph "Training (Counting)"
    Corpus[Text Corpus] --> Tokenizer
    Tokenizer --> Counter[Count N-Grams]
    Counter --> ProbTable[Probability Lookup Table]
    end

    subgraph "Inference"
    Context["Input: 'I love ...'"] --> Lookup
    ProbTable --> Lookup[Fetch Counts]
    Lookup --> ArgMax[ArgMax Probability]
    ArgMax --> Output["Prediction: 'apple'"]
    end
```
