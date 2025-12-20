[< 返回上级](README.md)

# LoRA (低秩适应)

## 1. 详细描述

### 定义

**LoRA** 是一种 PEFT (参数高效微调) 技术，它冻结预训练的模型权重并注入可训练的秩分解矩阵。

### 内在维度假设

假设在微调期间权重的变化 ($\Delta W$) 具有较低的“内在秩 (intrinsic rank)”。我们不需要更新完整的高维矩阵。

---

## 2. 工作原理

### 低秩分解

对于预训练的权重矩阵 $W_0 \in \mathbb{R}^{d \times k}$，更新被约束为：
$$ W = W_0 + \Delta W = W_0 + BA $$
其中 $B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times k}$ 且秩 $r \ll \min(d, k)$。

- **前向传播**:
  $$ h = W_0 x + BA x $$
- **初始化**: $A$ 为随机高斯分布，$B$ 为零。因此开始时 $\Delta W = 0$。
- **缩放**: $\Delta W x = \frac{\alpha}{r} BA x$。调整 $\alpha$ (alpha) 的行为类似于调整学习率。

---

## 3. 优势

| 方面            | 全量微调 (Full Fine-Tuning) | LoRA (r=16)                  |
| :-------------- | :-------------------------- | :--------------------------- |
| **可训练参数**  | 100%                        | **< 0.1%**                   |
| **显存 (VRAM)** | 高 (所有权重的优化器状态)   | **低** (仅 A, B)             |
| **存储**        | 检查点 = 模型大小 (GBs)     | 检查点 = 适配器 (MBs)        |
| **推理**        | 无开销 (如果合并)           | 无开销 (计算 $W = W_0 + BA$) |

![Mermaid Diagram](../../../assets/images/mermaid_f6a08c47.png)

---

## 4. 代码实现 (PyTorch)

**LoRA 线性层** 的实现。

```python
import torch
import torch.nn as nn
import math

class LoRALayer(nn.Module):
    def __init__(self, in_features, out_features, rank=16, alpha=32):
        super().__init__()
        # 1. 标准线性层 (冻结)
        self.linear = nn.Linear(in_features, out_features)
        self.linear.weight.requires_grad = False

        # 2. LoRA 矩阵 (可训练)
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        self.scale = alpha / rank
        self.reset_parameters()

    def reset_parameters(self):
        # 使用高斯分布初始化 A，使用零初始化 B
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        # h = Wx + (BA)x * scale
        original_output = self.linear(x)
        lora_output = (x @ self.lora_A.T @ self.lora_B.T) * self.scale
        return original_output + lora_output
```

---

## 5. Engineering Insights

### 秩 ($r$) vs Alpha ($\alpha$)

- **秩 (Rank)**: 决定适配器的容量。对于 7B 模型，$r=8$ 或 $r=16$ 是标准的。
- **Alpha**: 缩放因子。
  - 如果 `alpha` 很高，LoRA 更新相对于基础模型有更强的影响。
  - **经验法则**: 设置 `alpha = 2 * r` (例如，$r=16, \alpha=32$)。

### 权重合并

- 为了部署，我们将 LoRA 权重 **合并** 回基础模型以消除推理延迟。
- $W_{merged} = W_0 + \frac{\alpha}{r} BA$.
- 这将模型架构恢复到其原始状态，因此推理不需要特殊代码。
