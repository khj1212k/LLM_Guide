[< Go to Parent](README.md)

# BERT (Bidirectional Encoder Representations from Transformers)

## 1. Detailed Description

### Definition

**BERT** is a model published by Google in 2018. It stacks **Transformer Encoders** to understand the **Bidirectional** context of text.

### History

- **Paper**: "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" (Devlin et al., 2018).
- **Impact**: It established the "Pre-training + Fine-tuning" paradigm, often referred to as NLP's "ImageNet Moment".

---

## 2. Operating Principle

### A. Input Representation

BERT combines three embeddings:
$$ Input = TokenEmb + SegmentEmb + PosEmb $$

1.  **Token Embeddings**: WordPiece vectors.
2.  **Segment Embeddings**: Distinguishes Sentence A from Sentence B.
3.  **Position Embeddings**: Learnable position vectors.

### B. Pre-training Objectives

#### 1. MLM (Masked Language Modeling)

A "Cloze Task" to understand context.

- Select 15% of tokens.
  - 80%: Replace with `[MASK]`.
  - 10%: Replace with a random word (Noise).
  - 10%: Keep original (To match fine-tuning distribution).

#### 2. NSP (Next Sentence Prediction)

Predicts relationship between sentences.

- Input: `[CLS] Sent A [SEP] Sent B`
- Goal: Classification `IsNext` / `NotNext`.
- _Note_: Later models (RoBERTa) proved NSP is not essential.

---

## 3. Fine-tuning Strategies

Comparison of input/output schemas for different tasks:

| Task           | Input                     | Output                                   |
| :------------- | :------------------------ | :--------------------------------------- |
| **Sentiment**  | `[CLS] Review`            | `[CLS]` vector $\to$ Positive/Negative   |
| **QA (SQuAD)** | `[CLS] Q [SEP] Paragraph` | Predict `Start/End` indices in Paragraph |
| **NER**        | `[CLS] Sentence`          | Classify each token vector               |

### Visual Diagram

```mermaid
graph TD
    subgraph Input_Processing
    Raw["Sentence A + Sentence B"] --> Tokens["[CLS] Tok1 .. [SEP] Tok2 .. [SEP]"]
    Tokens --> Sum["Sum(Token, Segment, Pos)"]
    end

    Sum --> Encoder["Transformer Encoder (12/24 Layers)"]
    Encoder --> H["Hidden States (Last Layer)"]

    H -- "[CLS] Vector" --> NSP_Head["NSP Classifier"]
    H -- "[MASK] Vector" --> MLM_Head["Masked Word Prediction"]
```
