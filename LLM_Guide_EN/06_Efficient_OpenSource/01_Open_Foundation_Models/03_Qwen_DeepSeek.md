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

![Mermaid Diagram](../../../assets/images/mermaid_6fc9172e.png)

---

## 4. Engineering Insights

### DeepSeek's "Price War" architecture

- **MLA (Memory)**: Reducing KV cache allows serving 10x more users per GPU.
- **MoE (Compute)**: Activating only a small subset of parameters (e.g., 37B active out of 671B for DeepSeek-V3) drastically cuts FLOPs.
- This architectural efficiency allowed DeepSeek to price their API at 1/10th of GPT-4.

### Qwen's Post-training Recipe

- **Code Switch**: Qwen-2 was trained on a massive mix of English and Chinese data.
- **Math**: Heavily fine-tuned on GSM8K and MATH datasets using "Rejection Sampling" (Generate 100 solutions, keep the correct ones, retrain).
