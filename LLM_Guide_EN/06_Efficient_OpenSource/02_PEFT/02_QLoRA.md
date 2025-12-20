[< Go to Parent](README.md)

# QLoRA (Quantized LoRA)

## 1. Detailed Description

### Definition

**QLoRA** combines 4-bit quantization with LoRA to enable fine-tuning of massive models (e.g., 65B) on a single consumer GPU (e.g., 24GB/48GB VRAM), without performance degradation.

### History

- **Paper**: "QLoRA: Efficient Finetuning of Quantized LLMs" (Tim Dettmers et al., 2023).

---

## 2. Key Innovations

### A. 4-bit NormalFloat (NF4)

Standard 4-bit Float/Int quantization assumes uniform distribution. Neural network weights, however, usually follow a **Normal Distribution**.

- **NF4**: Is an information-theoretically optimal data type that maps the quantiles of a normal distribution to 4-bit bins.
- It captures the "bell curve" shape of weights better than standard linear quantization.

### B. Double Quantization

Quantization requires storing constants (scale factors) to de-quantize later.

- In block-wise quantization, these constants themselves take up memory (e.g., 32-bit floats).
- **Double Quant**: We quantize the quantization constants themselves (from 32-bit to 8-bit).
- Saves ~0.37 bits per parameter (Small, but adds up for 65B parameters).

### C. Paged Optimizers

Uses NVIDIA Unified Memory feature.

- If the GPU runs out of memory (OOM) due to optimizer spikes, it automatically "pages out" optimizer states to the **CPU RAM**.
- Allows training even when the GPU memory is strictly tight.

---

## 3. Comparison

| Method              | Base Model Precision | VRAM Req (65B) | Performance        |
| :------------------ | :------------------- | :------------- | :----------------- |
| **Full Finetuning** | 16-bit (FP16)        | > 780 GB       | Baseline           |
| **LoRA**            | 16-bit (FP16)        | > 120 GB       | Match Baseline     |
| **QLoRA**           | **4-bit (NF4)**      | **< 48 GB**    | **Match Baseline** |

![Mermaid Diagram](../../../assets/images/mermaid_d42da0b9.png)

---

## 4. Implementation Logic

Simplified logic for **4-bit Quantization**.

```python
def quantize_4bit(tensor):
    # 1. Normalize tensor to [-1, 1] (Divided by absolute max)
    abs_max = tensor.abs().max()
    scale = abs_max / 7.0  # 4-bit range is [-7, 7] (roughly)

    # 2. Round to nearest integer
    quantized = (tensor / scale).round().clamp(-7, 7).to(torch.int8)

    return quantized, scale

def dequantize_4bit(quantized, scale):
    return quantized.float() * scale
```

---

## 5. Engineering Insights

### Impact on Training Speed

- QLoRA saves **VRAM**, but is **slower** than LoRA in terms of wall-clock time.
- **Reason**: The model weights are stored in 4-bit, but must be dequantized to BF16 for every matrix multiplication (Forward/Backward pass), adding computational overhead.

### Loss of Precision

- NF4 is remarkably robust, but it is effectively a "lossy compression".
- Although minimal, there is a slight degradation compared to 16-bit LoRA.
- For most applications (Chat, RAG), this is negligible compared to the ability to run a larger model (e.g., 70B QLoRA > 13B FP16).
