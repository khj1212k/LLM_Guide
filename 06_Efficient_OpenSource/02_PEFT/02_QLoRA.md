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

```mermaid
graph TD
    subgraph "QLoRA Pipeline"
    FP16[FP16 Weights] -- "Quantize" --> NF4[NF4 Base Weights (Frozen)]

    NF4 --> MatMul
    Input --> MatMul

    MatMul -- "Dequantize on-the-fly" --> Compute[FP16 Computation]

    Input --> LoRA[LoRA Adapter (FP16, Trainable)]
    LoRA --> Add((+))
    Compute --> Add
    end
```
