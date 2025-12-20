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

![Mermaid Diagram](../../../assets/images/mermaid_a0c52c5d.png)

---

## 4. Implementation Code (PyTorch)

Logic for **MLM Masking**.

```python
import torch

def mask_tokens(inputs: torch.Tensor, tokenizer, mlm_probability=0.15):
    """
    Prepare masked tokens inputs/labels for masked language modeling: 80% MASK, 10% random, 10% original.
    """
    labels = inputs.clone()

    # 1. Create mask array
    probability_matrix = torch.full(labels.shape, mlm_probability)

    # Special tokens (CLS, SEP, PAD) should not be masked
    special_tokens_mask = [
        tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True)
        for val in labels.tolist()
    ]
    probability_matrix.masked_fill_(torch.tensor(special_tokens_mask, dtype=torch.bool), value=0.0)

    # 2. Sample mask indices
    masked_indices = torch.bernoulli(probability_matrix).bool()
    labels[~masked_indices] = -100  # We only compute loss on masked tokens

    # 80% replace with [MASK]
    indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
    inputs[indices_replaced] = tokenizer.convert_tokens_to_ids(tokenizer.mask_token)

    # 10% replace with random word
    indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
    random_words = torch.randint(len(tokenizer), labels.shape, dtype=torch.long)
    inputs[indices_random] = random_words[indices_random]

    # The remaining 10% are kept as original (but labeled for loss)

    return inputs, labels
```

---

## 5. Engineering Insights

### Pre-training Cost

- BERT-Large trained on 64 TPUs for 4 days.
- **Batch Size Matters**: BERT uses a large batch size (256 sequences $\times$ 512 tokens = 128k tokens/step). Large batches stabilize gradients in Transformers.

### Divergence of Representation

- **Anisotropy Problem**: BERT embeddings tend to occupy a narrow cone in the vector space (not uniformly distributed).
- This means `Cosine Similarity` between two random words is often high (e.g., 0.9), making raw BERT embeddings (without fine-tuning) poor for semantic search.
- **Solution**: Use **SimCSE** or **Sentence-BERT** (Contrastive Learning) to fix the distribution.
