[< Go to Parent](README.md)

# Positional Encoding

## 1. Detailed Description

### Definition

**Positional Encoding** injects information about the **relative or absolute position** of tokens into the Transformer, which is inherently permutation-invariant (order-agnostic).

### Types

1.  **Sinusoidal (Absolute)**: Fixed sine/cosine functions (Original Transformer).
2.  **Learnable (Absolute)**: Position embeddings are learned parameters (BERT, GPT-2).
3.  **RoPE (Relative)**: Rotates embedding vectors to encode relative distances (standard for LLaMA, PaLM).
4.  **ALiBi (Relative)**: Adds static bias penalties to attention scores based on distance.

---

## 2. Operating Principle

### A. Sinusoidal Encoding (Original)

Adds fixed sine and cosine waves of different frequencies.
$$ PE*{(pos, 2i)} = \sin(pos / 10000^{2i/d*{model}}) $$
$$ PE*{(pos, 2i+1)} = \cos(pos / 10000^{2i/d*{model}}) $$

- **Feature**: Allows the model to potentially extrapolate to sequence lengths longer than seen during training.

### B. RoPE (Rotary Positional Embedding)

Used in most modern LLMs (LLaMA, Mistral). Instead of adding a vector, it **rotates** the query and key vectors.

- **Concept**: The dot product $q \cdot k$ should depend only on the relative distance $m-n$.
- **Formula**:
  $$ \begin{pmatrix} x_1' \\ x_2' \end{pmatrix} = \begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} $$
- **Benefit**: Better extrapolation and stability for long context windows.

---

## 3. Comparison Table

| Method         | Mechanism           | Pos Type     | Used In                  |
| :------------- | :------------------ | :----------- | :----------------------- |
| **Sinusoidal** | Add Sine/Cosine     | Absolute     | Transformer (2017)       |
| **Learnable**  | Learned Parameter   | Absolute     | BERT, GPT-2              |
| **RoPE**       | **Vector Rotation** | **Relative** | **LLaMA, PaLM, Mistral** |
| **ALiBi**      | Attention Bias      | Relative     | BLOOM, MPT               |

---

## 4. Implementation Code (PyTorch)

A standard implementation of **RoPE (Rotary Positional Embedding)**.

```python
import torch

def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    # Calculate frequencies: 1 / theta^(2i/dim)
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)  # Position (0 to end)

    # Outer product to get (pos, freq) combinations
    freqs = torch.outer(t, freqs).float()  # (Seq_Len, Dim/2)

    # Polar form for complex numbers: exp(i * m * theta)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # Complex64
    return freqs_cis

def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor):
    # Reshape as complex: (B, L, H, D) -> (B, L, H, D/2) complex
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    # Broadcasting rotation
    freqs_cis = freqs_cis[0:xq.shape[1]].view(1, xq.shape[1], 1, -1) # (1, L, 1, D/2)

    # Rotate: element-wise multiplication in complex space
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)

    return xq_out.type_as(xq), xk_out.type_as(xk)
```

---

## 5. Engineering Insights

### Extrapolation Ability

- Models trained on 2k context (like LLaMA 1) can sometimes work on 4k context inference using **NTK-Aware Scaling**.
- **RoPE Scaling**: By interpolating the position indices (e.g., treating position 2048 as 1024), we can "stretch" the trained capacity to longer contexts without full retraining.

### Standard Theta Value

- LLaMA 1/2 used `theta = 10000`.
- LLaMA 3 / CodeLlama uses much larger `theta` (e.g., 500,000 or 1,000,000) to support 100k+ context windows (handling lower frequencies for distant tokens).
