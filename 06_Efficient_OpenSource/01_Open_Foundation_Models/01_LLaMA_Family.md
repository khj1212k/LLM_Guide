[< Go to Parent](README.md)

# LLaMA Family (Meta)

## 1. Detailed Description

### Definition

**LLaMA (Large Language Model Meta AI)** is a family of open-weight models released by Meta. It set the standard for open-source LLMs, proving that smaller, well-trained models can outperform larger ones (Chinchilla Optimality).

### History

- **LLaMA 1 (Feb 2023)**: Proved 13B models could beat GPT-3 (175B) on some metrics. Non-commercial.
- **LLaMA 2 (July 2023)**: Allowed commercial use. RLHF-aligned Chat versions released.
- **LLaMA 3 (April 2024)**: Trained on 15T tokens. 8B model outperforms GPT-3.5.

---

## 2. Architecture Details

LLaMA modifies the standard Transformer for stability and performance.

### A. Pre-normalization (RMSNorm)

Normalizes inputs using Root Mean Square (RMS) instead of Mean+Variance.
$$ \bar{a}\_i = \frac{a_i}{\text{RMS}(a)} g_i, \quad \text{RMS}(a) = \sqrt{\frac{1}{n} \sum a_i^2} $$

- **Benefit**: Simpler calculation and better training stability.

### B. SwiGLU Activation

Replaces ReLU with Swish-Gated Linear Unit.
$$ \text{SwiGLU}(x, W, V, b, c) = \text{Swish}\_\beta(xW + b) \otimes (xV + c) $$

- **Benefit**: Empirically yields better performance.

### C. RoPE (Rotary Positional Embeddings)

Injects relative position by rotating Query/Key vectors.

---

## 3. Model Comparison

| Model       | Params  | Data           | Context | Feature                               |
| :---------- | :------ | :------------- | :------ | :------------------------------------ |
| **LLaMA 1** | 7B-65B  | 1.4T Tokens    | 2k      | The beginning of Open LLM era.        |
| **LLaMA 2** | 7B-70B  | 2.0T Tokens    | 4k      | GQA (Grouped Query Attention) on 70B. |
| **LLaMA 3** | 8B, 70B | **15T Tokens** | 8k      | 128k Vocab (More efficient encoding). |

```mermaid
graph TD
    Input --> RMSNorm1
    RMSNorm1 --> Attn[RoPE Self-Attention]
    Attn --> Add1((+))
    Input --> Add1

    Add1 --> RMSNorm2
    RMSNorm2 --> FFN[SwiGLU FFN]
    FFN --> Add2((+))
    Add1 --> Add2

    Add2 --> Output
```
