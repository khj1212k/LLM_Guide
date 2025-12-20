[< Go to Parent](README.md)

# Tokenization (BPE & Subword)

## 1. Detailed Description

### Definition

**Tokenization** is the process of breaking text into smaller units (Tokens) for the model. Modern LLMs use **Subword Tokenization**, which balances the efficiency of word-level and the flexibility of character-level methods.

### Key Characteristics

- **OOV Resolution**: Handles "Unknown" words by breaking them into known subwords (e.g., `athleisure` $\to$ `ath` + `leisure`).
- **Compression**: Representing frequent words as single tokens and rare words as multiple tokens optimally compresses text.

---

## 2. Algorithms (BPE)

### A. BPE (Byte Pair Encoding)

Used by **GPT-2, GPT-3, LLaMA**. It iteratively merges the most frequent adjacent pair of characters.

**Step-by-Step Merge Algorithm**:

1.  **Initialize**: Split all words into characters. Add end-of-word symbol `</w>`.
    - Corpus: `hug</w>` (10), `pug</w>` (5), `pun</w>` (12), `bun</w>` (4)
    - Vocab: `h, u, g, p, n, b, </w>`
2.  **Count Pairs**:
    - `u, g`: 10 + 5 = 15
    - `u, n`: 12 + 4 = 16 (Most frequent!)
    - `h, u`: 10 ...
3.  **Merge**: Merge `(u, n)` $\to$ `un`.
    - Vocab update: `un` added.
    - Corpus update: `h, u, g` $\to$ `p, un</w>`, `b, un</w>`.
4.  **Repeat**: Continue until vocab size reaches limit (e.g., 32k, 50k).

### B. Byte-Level BPE (BBPE)

GPT-2 introduced this to handle **any Unicode character**.

- Instead of running BPE on Unicode characters (which is huge, >100k), it runs on **Bytes** (UTF-8 binary, size 256).
- Ensures meaningful tokens can be constructed for any language or emoji without `<UNK>` tokens.

---

## 3. Comparison

| Algorithm         | Base Unit   | Merge Criteria   | Used In                        |
| :---------------- | :---------- | :--------------- | :----------------------------- |
| **BPE**           | Characters  | Frequency        | GPT-2/3, LLaMA, RoBERTa        |
| **WordPiece**     | Characters  | Likelihood       | BERT, DistilBERT               |
| **SentencePiece** | Bytes/Chars | Log-Likelihood   | T5, ALBERT (Language Agnostic) |
| **Unigram**       | Subwords    | Probability Drop | SentencePiece Default          |

### Visual Diagram

![Mermaid Diagram](../../../assets/images/mermaid_f9a2f4ee.png)

---

## 4. Implementation Code (Python)

Minimal implementation of the **BPE Merge** logic.

```python
import collections

def get_stats(vocab):
    pairs = collections.defaultdict(int)
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[symbols[i], symbols[i+1]] += freq
    return pairs

def merge_vocab(pair, v_in):
    v_out = {}
    bigram = ' '.join(pair)
    replacement = ''.join(pair)

    for word in v_in:
        # Replace "u n" with "un"
        w_out = word.replace(bigram, replacement)
        v_out[w_out] = v_in[word]
    return v_out

# Initial Corpus (word frequencies)
# 'h u g </w>' : 10
vocab = {'h u g </w>': 10, 'p u g </w>': 5, 'p u n </w>': 12, 'b u n </w>': 4}

num_merges = 10
for i in range(num_merges):
    pairs = get_stats(vocab)
    if not pairs:
        break
    best = max(pairs, key=pairs.get)
    vocab = merge_vocab(best, vocab)
    print(f"Merge #{i+1}: {best} -> {''.join(best)}")
```

---

## 5. Engineering Insights

### Vocabulary Size Trade-off

- **Small Vocab (e.g., 30k)**: Fewer parameters in embedding matrix, but sequences become longer (more splits). Training is slower per epoch.
- **Large Vocab (e.g., 100k - GPT-4)**: Shorter sequences (efficient compression), but embedding matrix grows huge ($100k \times 4096 \approx 400MB$).
- **Multilingual Support**: LLaMA-3 increased vocab to 128k significantly to better support non-English languages (reducing sequence length for Korean, etc.).

### Padding & Special Tokens

- Always handle `<PAD>`, `<BOS>`, `<EOS>` carefully.
- A common bug is masking padding tokens incorrectly, leading to `NaN` loss.
