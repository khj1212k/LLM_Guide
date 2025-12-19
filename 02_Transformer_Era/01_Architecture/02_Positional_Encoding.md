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
