[< 返回上级](README.md)

# 自注意力机制 (Self-Attention)

## 1. 详细描述

### 定义

**自注意力 (Self-Attention)** 是一种机制，用于计算句子中每个单词与**所有其他单词**之间的关系强度（注意力分数），以捕捉上下文。它是“Transformer”架构的核心。

### 历史

- **论文**: "Attention Is All You Need" (Vaswani et al., Google, 2017).
- **影响**: 它用并行处理取代了 RNN，开启了大语言模型 (LLM) 的时代。

### 主要特征

- **查询-键-值 (Q, K, V)**: 灵感来自搜索引擎。通过匹配查询 (Query) 和键 (Key) 来检索引值 (Value)。
- **长距离依赖**: 任意两个位置之间的距离始终为 1（直接连接），解决了 RNN 的梯度消失问题。
- **并行化**: 通过矩阵乘法同时计算所有 token 的交互。

---

## 2. 工作原理

### A. 缩放点积注意力 (单头)

注意力是使用三个向量计算的：**查询 (Query), 键 (Key), 和 值 (Value)**。

$$ Attention(Q, K, V) = \text{softmax} \left( \frac{QK^T}{\sqrt{d_k}} \right) V $$

1.  **相似度 ($QK^T$)**: Query 和 Key 的点积，用于衡量相关性。
    - 维度: $(L, d_k) \times (d_k, L) \rightarrow (L, L)$ ($L$: 序列长度)。
2.  **缩放 ($\sqrt{d_k}$)**: 除以 $\sqrt{d_k}$ 以防止点积过大，导致 Softmax 梯度消失。
3.  **Softmax**: 将分数转换为概率分布（和为 1），产生 **注意力权重**。
4.  **加权求和 ($AV$)**: 根据这些权重对 Value 向量进行聚合。

### B. 多头注意力 (Multi-Head Attention)

模型在不同的位置关注来自不同表示子空间的信息。
$$ MultiHead(Q, K, V) = Concat(head_1, ..., head_h)W^O $$
$$ \text{其中 } head_i = Attention(QW_i^Q, KW_i^K, VW_i^V) $$

- 将输入拆分为 $h$ 个头，并行执行注意力，并将结果拼接。
- 最后，使用 $W^O$ 投影回模型维度 $d_{model}$。

---

## 3. 流程示例

**句子**: "The animal didn't cross the street because **it** was too tired."
**目标**: 解决 **"it"** 指代什么。

1.  **输入嵌入**: "it" $\rightarrow [1.2, -0.5, ...]$。
2.  **Q, K, V 生成**: 乘以权重矩阵 $W^Q, W^K, W^V$。
3.  **分数计算**:
    - $q_{it} \cdot k_{animal} = 10.5$ (高匹配)
    - $q_{it} \cdot k_{street} = 0.1$ (低匹配)
4.  **Softmax**: $\text{Prob}(animal) = 0.85$, $\text{Prob}(street) = 0.05$。
5.  **加权求和**: "it" 的输出向量变成了主要是 "animal" + 少量 "street" 的混合。
6.  **结果**: "it" 在上下文中吸收了 "animal" 的含义。

### 可视化图表 (矩阵视图)

![Mermaid Diagram](../../../assets/images/mermaid_b1a5a849.png)

---

## 4. 代码实现 (PyTorch)

**多头注意力 (Multi-Head Attention)** 的清晰实现（`nn.MultiheadAttention` 的核心）。

```python
import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Q, K, V 的线性层
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        # Q, K, V: (Batch, Heads, Seq_Len, d_k)
        # 1. 矩阵乘法 Q * K^T
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 2. 应用掩码 (可选)
        if mask is not None:
             scores = scores.masked_fill(mask == 0, -1e9)

        # 3. Softmax
        attn_weights = torch.softmax(scores, dim=-1)

        # 4. 矩阵乘法 Weights * V
        output = torch.matmul(attn_weights, V)
        return output

    def forward(self, x, mask=None):
        batch_size = x.size(0)

        # 1. 线性投影
        Q = self.W_q(x) # (B, L, D)
        K = self.W_k(x)
        V = self.W_v(x)

        # 2. 分割多头: (B, L, H, d_k) -> (B, H, L, d_k)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # 3. 注意力计算
        attn_output = self.scaled_dot_product_attention(Q, K, V, mask)

        # 4. 拼接多头: (B, H, L, d_k) -> (B, L, D)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        # 5. 输出投影
        return self.W_o(attn_output)
```

---

## 5. 工程见解

### 内存复杂度 ($O(L^2)$)

- 注意力矩阵是 $L \times L$ (序列长度平方)。
- **影响**:
  - 4k 上下文 $\to$ 1600 万元素。
  - 100k 上下文 $\to$ 100 亿元素 (内存溢出 OOM!)。
- **解决方案**: FlashAttention (内核优化), Linear Attention, 或 Sparse Attention。

### 数值稳定性

- 为什么要除以 $\sqrt{d_k}$？
- 如果 $d_k$ 很大，点积会变得很大，将 Softmax 推向梯度极小 ($\approx 0$) 的区域。
- 缩放确保梯度平滑流动。
