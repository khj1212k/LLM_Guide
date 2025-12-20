[< 返回上级](README.md)

# 循环神经网络 (RNN & LSTM)

## 1. 详细描述

### 定义

**RNN** 是一种专为序列数据设计的神经网络，其中前一步的输出会被反馈作为当前步的输入（循环，Recurrence）。**LSTM (长短期记忆网络)** 通过引入“门控 (Gate)”机制改进了 RNN，解决了梯度消失问题，从而能够学习长期依赖关系。

### 历史

- **RNN**: 出现于 20 世纪 80 年代，深受训练不稳定性的困扰。
- **LSTM**: 由 **Hochreiter & Schmidhuber (1997)** 提出。在 2010 年代初成为 NLP 的标准。
- **GRU**: Cho 等人 (2014) 提出的 LSTM 的简化变体。

---

## 2. 工作原理

### A. 朴素 RNN (Vanilla RNN)

$$ h*t = \tanh(W_h h*{t-1} + W_x x_t + b) $$

- **问题**: **梯度消失 (Vanishing Gradient)**。在随时间反向传播 (BPTT) 过程中，梯度被反复相乘：$\frac{\partial L}{\partial h_0} = \prod (\text{Jacobian})$。如果权重很小 (<1)，梯度就会消失，模型会“遗忘”早期的输入。

### B. LSTM 架构 (门控机制)

LSTM 维护一个独立的 **细胞状态 ($C_t$)**（信息高速公路），并通过三个门来控制信息流：

1.  **遗忘门 ($f_t$)**: 决定从细胞状态中删除什么。
    $$ f*t = \sigma(W_f \cdot [h*{t-1}, x_t] + b_f) $$
2.  **输入门 ($i_t$)**: 决定存储什么新信息。
    $$ i*t = \sigma(W_i \cdot [h*{t-1}, x*t] + b_i) $$
    $$ \tilde{C}\_t = \tanh(W_C \cdot [h*{t-1}, x_t] + b_C) $$
3.  **更新细胞**:
    $$ C*t = f_t \* C*{t-1} + i_t \* \tilde{C}\_t $$
4.  **输出门 ($o_t$)**: 决定输出什么作为隐藏状态。
    $$ o*t = \sigma(W_o \cdot [h*{t-1}, x_t] + b_o) $$
    $$ h_t = o_t \* \tanh(C_t) $$

---

## 3. 流程示例

**句子**: "The sky is blue" (预测 'blue')

1.  **Time 1 ('The')**: $h_1$ 编码 "句子开始"。
2.  **Time 2 ('sky')**: $h_2$ 编码 "主语是 sky"。
3.  **Time 3 ('is')**: $h_3$ 编码 "sky is..."。
4.  **Time 4 (Pred)**: $h_4$ 使用累积的上下文 $h_3$ 来预测 'blue'。

### 可视化图表

![Mermaid Diagram](../../../assets/images/mermaid_35185588.png)

---

## 4. 代码实现 (PyTorch)

理解 `nn.LSTMCell` (手动循环) 与 `nn.LSTM` (优化的 CUDNN) 的区别。

```python
import torch
import torch.nn as nn

# 1. 高级 API (推荐)
lstm_layer = nn.LSTM(input_size=10, hidden_size=20, batch_first=True)

# 输入: (Batch, Seq_Len, Feature) -> (1, 5, 10)
x = torch.randn(1, 5, 10)
output, (h_n, c_n) = lstm_layer(x)
print(f"Output shape: {output.shape}") # (1, 5, 20)

# 2. 底层原理 (概念逻辑)
class NaiveLSTMCell(nn.Module):
    def __init__(self, input_sz, hidden_sz):
        super().__init__()
        self.W = nn.Linear(input_sz + hidden_sz, 4 * hidden_sz) # 4个门打包在一起

    def forward(self, x, state):
        h, c = state
        # 拼接输入和隐藏状态
        combined = torch.cat([x, h], dim=1)
        gates = self.W(combined)

        # 分割成 4 块 (输入, 遗忘, 细胞, 输出)
        i, f, g, o = torch.chunk(gates, 4, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)

        # 新细胞状态 & 隐藏状态
        c_new = (f * c) + (i * g)
        h_new = o * torch.tanh(c_new)
        return h_new, c_new
```

---

## 5. 工程见解

### 为什么 RNN 很难训练？

1.  **梯度消失**:
    - 通过时间计算梯度涉及权重矩阵 $W$ 的重复乘法。
    - 如果 $W$ 的特征值 < 1，梯度 $\to 0$（权重通过停止更新）。
    - 如果 $W$ 的特征值 > 1，梯度 $\to \infty$（爆炸）。
2.  **解决方案**:
    - **梯度裁剪 (Gradient Clipping)**: `torch.nn.utils.clip_grad_norm_` 解决梯度爆炸。
    - **门控机制 (LSTM/GRU)**: 加性更新 ($C_t = f_t C_{t-1} + ...$) 创建了一个梯度的“高速公路”。
