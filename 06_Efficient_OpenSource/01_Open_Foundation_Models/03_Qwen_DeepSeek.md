[< Go to Parent](README.md)

# Qwen (Alibaba) & DeepSeek (DeepSeek AI)

## 1. Detailed Description

### Definition

Chinese open-weights models effectively competing with LLaMA and GPT-4, particularly excelling in **Math**, **Code**, and **Reasoning**.

---

## 2. DeepSeek-V2/V3 Architecture

DeepSeek introduced significant architectural innovations to lower inference costs.

### A. MLA (Multi-Head Latent Attention)

Standard Multi-Head Attention (MHA) has a huge Key-Value (KV) cache bottleneck.
MLA compresses the KV heads into a single **Latent Vector**.

- **MHA**: Stores $d_k \times h$ heads per token.
- **MLA**: Projects inputs into a low-rank latent vector $c_{KV}$, then projects them back to generate keys/values on the fly during computation.
- **Benefit**: Drastically reduces KV cache VRAM usage (up to 93% reduction), enabling very large batch sizes.

### B. DeepSeek-MoE

Instead of 8 huge experts (like Mixtral), DeepSeek uses many **fine-grained experts** (e.g., 64 experts) and activates more of them (e.g., 8).

- **Shared Experts**: Some experts are "always active" to capture common knowledge, while routed experts capture specialized knowledge.

---

## 3. Qwen (Tongyi Qianwen)

**Qwen-2** series (0.5B to 72B) focuses on universality.

- **Code/Math**: Pre-trained on a vast amount of synthetic code and math data.
- **GQA**: Uses Grouped Query Attention for faster inference.
- **Dual Chunk Attention**: Splitting attention into chunks to handle 128k context windows efficiently.

### Visual Diagram (MLA)

```mermaid
graph TD
    Input --> DownProj[Down-Projection (Compression)]
    DownProj --> Latent[Latent Vector c_KV]
    Latent --> UpProj[Up-Projection]
    UpProj --> Key
    UpProj --> Value

    Input --> Query
    Query --> Attn[Attention]
    Key --> Attn
    Value --> Attn

    style Latent fill:#f9f,stroke:#333,stroke-width:2px
```
