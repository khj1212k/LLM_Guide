[< 返回上级](README.md)

# QLoRA (量化 LoRA)

## 1. 详细描述

### 定义

**QLoRA** 将 4-bit 量化与 LoRA 相结合，允许在单个消费级 GPU (例如 24GB/48GB VRAM) 上微调海量模型 (例如 65B)，且没有性能下降。

### 历史

- **论文**: "QLoRA: Efficient Finetuning of Quantized LLMs" (Tim Dettmers et al., 2023).

---

## 2. 关键创新

### A. 4-bit NormalFloat (NF4)

标准的 4-bit Float/Int 量化假设均匀分布。然而，神经网络权重通常遵循 **正态分布**。

- **NF4**: 是一种信息论上最优的数据类型，它将正态分布的分位数映射到 4-bit bin。
- 它比标准线性量化更好地捕捉权重的“钟形曲线”形状。

### B. 双重量化 (Double Quantization)

量化需要存储常数（比例因子）以便稍后进行反量化。

- 在块级量化中，这些常数本身占用内存（例如 32-bit floats）。
- **双重量化**: 我们对量化常数本身进行量化（从 32-bit 到 8-bit）。
- 每个参数节省约 0.37 bits（虽然小，但对于 65B 参数来说积少成多）。

### C. 分页优化器 (Paged Optimizers)

利用 NVIDIA 统一内存特性。

- 如果由于优化器峰值导致 GPU 内存不足 (OOM)，它会自动将优化器状态“分页”到 **CPU RAM**。
- 允许在 GPU 内存非常紧张的情况下进行训练。

---

## 3. 对比

| 方法         | 基础模型精度    | VRAM 需求 (65B) | 性能         |
| :----------- | :-------------- | :-------------- | :----------- |
| **全量微调** | 16-bit (FP16)   | > 780 GB        | 基准         |
| **LoRA**     | 16-bit (FP16)   | > 120 GB        | 匹配基准     |
| **QLoRA**    | **4-bit (NF4)** | **< 48 GB**     | **匹配基准** |

![Mermaid Diagram](../../../assets/images/mermaid_d42da0b9.png)

---

## 4. 实现逻辑

**4-bit 量化** 的简化逻辑。

```python
def quantize_4bit(tensor):
    # 1. 将张量归一化到 [-1, 1] (除以绝对最大值)
    abs_max = tensor.abs().max()
    scale = abs_max / 7.0  # 4-bit 范围是 [-7, 7] (大约)

    # 2. 舍入到最近的整数
    quantized = (tensor / scale).round().clamp(-7, 7).to(torch.int8)

    return quantized, scale

def dequantize_4bit(quantized, scale):
    return quantized.float() * scale
```

---

## 5. Engineering Insights

### 对训练速度的影响

- QLoRA 节省 **VRAM**，但在挂钟时间上比 LoRA **慢**。
- **原因**: 模型权重以 4-bit 存储，但在每次矩阵乘法（前向/后向传播）时必须反量化为 BF16，增加了计算开销。

### 精度损失

- NF4 非常鲁棒，但它实际上是一种“有损压缩”。
- 虽然极小，但与 16-bit LoRA 相比有轻微的下降。
- 对于大多数应用（聊天、RAG），与运行更大模型的能力相比（例如 70B QLoRA > 13B FP16），这是可以忽略不计的。
