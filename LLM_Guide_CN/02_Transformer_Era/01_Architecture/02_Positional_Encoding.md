[< 返回上级](README.md)

# 位置编码 (Positional Encoding)

## 1. 详细描述

### 定义

**位置编码 (Positional Encoding)** 向 Transformer 注入关于 Token **相对或绝对位置**的信息，因为 Transformer 本身是置换不变的（即不关注顺序）。

### 类型

1.  **正弦 (Sinusoidal, 绝对)**: 固定的正弦/余弦函数（原始 Transformer）。
2.  **可学习 (Learnable, 绝对)**: 位置嵌入是学习到的参数 (BERT, GPT-2)。
3.  **RoPE (旋转位置编码, 相对)**: 旋转嵌入向量以编码相对距离（LLaMA, PaLM 的标准）。
4.  **ALiBi (相对)**: 根据距离向注意力分数添加静态偏差惩罚。

---

## 2. 工作原理

### A. 正弦编码 (Sinusoidal)

添加不同频率的固定正弦和余弦波。
$$ PE*{(pos, 2i)} = \sin(pos / 10000^{2i/d*{model}}) $$
$$ PE*{(pos, 2i+1)} = \cos(pos / 10000^{2i/d*{model}}) $$

- **特点**: 允许模型外推到比训练时更长的序列长度。

### B. RoPE (旋转位置嵌入)

大多数现代 LLM (LLaMA, Mistral) 都在使用。它不是添加向量，而是**旋转**查询 (Query) 和键 (Key) 向量。

- **概念**: 点积 $q \cdot k$ 应该仅取决于相对距离 $m-n$。
- **公式**:
  $$ \begin{pmatrix} x_1' \\ x_2' \end{pmatrix} = \begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} $$
- **优势**: 更好的外推能力和长窗口稳定性。

---

## 3. 对比表

| 方法           | 机制           | 位置类型 | 用于                     |
| :------------- | :------------- | :------- | :----------------------- |
| **Sinusoidal** | 加 Sine/Cosine | 绝对     | Transformer (2017)       |
| **Learnable**  | 学习参数       | 绝对     | BERT, GPT-2              |
| **RoPE**       | **向量旋转**   | **相对** | **LLaMA, PaLM, Mistral** |
| **ALiBi**      | 注意力偏差     | 相对     | BLOOM, MPT               |

---

## 4. 代码实现 (PyTorch)

**RoPE (旋转位置嵌入)** 的标准实现。

```python
import torch

def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    # 计算频率: 1 / theta^(2i/dim)
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)  # 位置 (0 到 end)

    # 外积得到 (pos, freq) 组合
    freqs = torch.outer(t, freqs).float()  # (Seq_Len, Dim/2)

    # 复数的极坐标形式: exp(i * m * theta)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # Complex64
    return freqs_cis

def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor):
    # 重塑为复数: (B, L, H, D) -> (B, L, H, D/2) complex
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    # 广播旋转
    freqs_cis = freqs_cis[0:xq.shape[1]].view(1, xq.shape[1], 1, -1) # (1, L, 1, D/2)

    # 旋转: 复数空间中的逐元素乘法
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)

    return xq_out.type_as(xq), xk_out.type_as(xk)
```

---

## 5. Engineering Insights

### 外推能力 (Extrapolation)

- 在 2k 上下文训练的模型 (如 LLaMA 1) 有时可以通过 **NTK-Aware Scaling** 在 4k 上下文推理。
- **RoPE Scaling**: 通过插值位置索引（例如，将位置 2048 视为 1024），我们可以将训练好的容量“拉伸”到更长的上下文，而无需完全重新训练。

### 标准 Theta 值

- LLaMA 1/2 使用 `theta = 10000`。
- LLaMA 3 / CodeLlama 使用更大的 `theta`（例如 500,000 或 1,000,000）以支持 100k+ 上下文窗口（处理远距离 Token 的低频部分）。
