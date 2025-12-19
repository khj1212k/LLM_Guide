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

```mermaid
graph TD
    Raw["Raw Text: 'The hug'"] --> Bytes[Byte Sequence]
    Bytes -- "GPT-2 Approach" --> Initial["Initial: [T, h, e,  , h, u, g]"]

    subgraph "Merge Loop"
    Initial --> PairCount[Count Pairs]
    PairCount --> MaxPair[Select ('u', 'g')]
    MaxPair --> Merge[Merge -> 'ug']
    Merge --> Update[Vocab Update]
    end

    Update --> Final["Tokens: ['The', ' ', 'h', 'ug']"]
```
