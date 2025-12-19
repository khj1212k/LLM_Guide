[< Go to Parent](README.md)

# BART (Bidirectional and Auto-Regressive Transformers)

## 1. Detailed Description

### Definition

**BART** is a denoising autoencoder developed by Facebook AI. It combines a **Bidirectional Encoder** (like BERT) with an **Autoregressive Decoder** (like GPT).

### Key Characteristics

- **General Purpose**: Good at both understanding (classification) and generation (summarization, translation).
- **Noising Functions**: Trained by corrupting text with an arbitrary noising function and learning to reconstruct the original text.

---

## 2. Operating Principle

### Denoising Objectives

BART is trained to reconstruct the original document $X$ from a corrupted version $\tilde{X}$.
$$ L*{BART} = - \sum \log P(x_t | x*{<t}, \text{Encoder}(\tilde{X})) $$

BART uses a variety of noise transformations:

1.  **Token Masking**: Like BERT. `The [MASK] sat on the mat.`
2.  **Token Deletion**: Tokens are removed. The model must decide which positions are missing.
3.  **Text Infilling**: A span of text is replaced with a **single** mask token. (Similar to T5, but span lengths are sampled from a Poisson distribution).
4.  **Sentence Permutation**: Sentences are shuffled in random order. `Sentence B. Sentence A.`
5.  **Document Rotation**: A token is chosen at random effectively rotating the document to start with that token.

---

## 3. Architecture

BART connects BERT and GPT with Cross-Attention.

```mermaid
graph TD
    subgraph "Encoder (Bidirectional)"
    Noise[Corrupted Input] --> EncLayer[BERT-like Layers]
    end

    subgraph "Decoder (Autoregressive)"
    Shifted[Shifted Output] --> DecLayer[GPT-like Layers]
    end

    EncLayer -- "Cross Attention" --> DecLayer
    DecLayer --> Recon[Reconstructed Original]
```
