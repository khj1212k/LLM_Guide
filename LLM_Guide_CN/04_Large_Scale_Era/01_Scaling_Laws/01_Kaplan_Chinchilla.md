[< 返回上级](README.md)

# 缩放定律 (Scaling Laws)

## 1. 详细描述

### 定义

**缩放定律 (Scaling Laws)** 描述了 LLM 的性能（损失 Loss）与其关键资源：模型大小 ($N$)、数据集大小 ($D$) 和计算量 ($C$) 之间的可预测关系。它们遵循 **幂律 (Power Law)**。

### 历史

- **Kaplan et al. (OpenAI, 2020)**: "模型大小为王。" (促成了 GPT-3 的诞生)。
- **Chinchilla (DeepMind, 2022)**: "数据同样重要。" (促成了 LLaMA 等现代高效模型的诞生)。

---

## 2. 工作原理

### A. Kaplan 幂律

测试表明，随着资源呈指数增加，损失呈线性下降：
$$ L(N) \approx (N_c / N)^\alpha $$
$$ L(D) \approx (D_c / D)^\beta $$

- **含义**: 要将错误率减半，你需要 $\approx$10 倍的参数。

### B. Chinchilla 最优性

DeepMind 提出问题：“对于固定的计算预算 ($C$)，最优的 $N$ 和 $D$ 是多少？”

$$ N*{opt} \propto C^{0.5}, \quad D*{opt} \propto C^{0.5} $$

- **黄金比例**: **每个参数 20 个 Token**。
  - 如果你有一个 10B 的模型，你应该至少在 200B 的 tokens 上进行训练。
  - GPT-3 (175B) 在 300B tokens 上训练 $\to$ **训练不足** (本应约为 3.5T)。
  - LLaMA (65B) 在 1.4T tokens 上训练 $\to$ **最优**。

---

## 3. 可视化图表

![Mermaid Diagram](../../../assets/images/mermaid_80be0712.png)

---

## 4. Engineering Insights

### 数据质量 vs 数量

- **Gopher (DeepMind)** 表明，如果数据质量低，无论规模多大，模型性能都会饱和。
- **去重 (Deduping)**: 删除重复数据至关重要。使用重复 4-5 次的数据会导致严重的性能下降（双重下降现象）。

### “计算最优”前沿

- **Chinchilla 的遗产**: 2022 年以后几乎所有的模型 (LLaMA, Falcon, Mistral) 都遵循 Chinchilla 缩放（或者过度训练超越它）。
- **推理成本**: LLaMA 属于“过度训练”（在较小的模型上训练数万亿 token），因为从长远来看，**推理成本**通常比**训练成本**更昂贵。较小的、充分训练的模型服务成本更低。
