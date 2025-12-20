[< 返回上级](README.md)

# Word2Vec (词嵌入)

## 1. 详细描述

### 定义

**Word2Vec** 是 Google (Mikolov et al., 2013) 创建的一种技术，用于将单词表示为固定大小的 **稠密向量 (Dense Vectors)**。它基于分布假设：“出现在相似上下文中的单词具有相似的含义”，从而捕捉 **语义相似性**。

### 主要特征

- **分布式表示**: 语义分布在向量维度上。
- **向量运算**: 支持类比推理（例如：`King - Man + Woman = Queen`）。

---

## 2. 工作原理

它使用在一个无监督数据上训练的浅层神经网络。

### A. 架构

1.  **CBOW (连续词袋模型)**: 根据周围的上下文单词预测**中心词**。
2.  **Skip-gram**: 给定中心词，预测**上下文单词**。（对于低频词效果更好）。

### B. Skip-gram 目标函数

对于单词序列 $w_1, ..., w_T$，我们最大化平均对数概率：
$$ J(\theta) = \frac{1}{T} \sum*{t=1}^{T} \sum*{-c \le j \le c, j \ne 0} \log P(w\_{t+j} | w_t) $$
（$c$ 是窗口大小）。

使用 Softmax 计算成本太高（需要在整个词汇表 $|V|$ 上求和）。因此，我们使用 **负采样 (Negative Sampling)**。

### C. 负采样

不管是预测整个词汇表的概率，我们将其转化为二分类问题：

- **正样本对**: (当前词, 上下文词) $\rightarrow$ 标签 1。
- **负样本对**: (当前词, 语料库中的随机词) $\rightarrow$ 标签 0。
- 显著降低了计算成本（$|V| \rightarrow K$ 个负样本）。

---

## 3. 可视化图表

![Mermaid Diagram](../../../assets/images/mermaid_b1670adc.png)

---

## 4. 代码实现 (PyTorch)

一个简化的 **Skip-gram + 负采样** 逻辑。

```python
import torch
import torch.nn as nn

class SkipGramModel(nn.Module):
    def __init__(self, vocab_size, emb_dim):
        super().__init__()
        # 两个嵌入层: 目标词 (中心词) 和 上下文词
        self.target_emb = nn.Embedding(vocab_size, emb_dim)
        self.context_emb = nn.Embedding(vocab_size, emb_dim)

    def forward(self, target, context):
        # target: (Batch,), context: (Batch,)
        u = self.target_emb(target)   # (Batch, Emb)
        v = self.context_emb(context) # (Batch, Emb)

        # 点积 -> 相似度
        score = torch.sum(u * v, dim=1)
        return score

# 损失函数: Log Sigmoid 公式
def negative_sampling_loss(pos_scores, neg_scores):
    # 最大化正样本分数 (最小化 -log(sigmoid))
    pos_loss = -torch.log(torch.sigmoid(pos_scores)).mean()
    # 最小化负样本分数 (最小化 -log(1 - sigmoid) = -log(sigmoid(-neg)))
    neg_loss = -torch.log(torch.sigmoid(-neg_scores)).mean()
    return pos_loss + neg_loss
```

---

## 5. 工程见解

### 高频词的下采样 (Subsampling)

- 像 "the", "a", "is" 这样的词出现得太频繁，携带的信息却很少。
- Word2Vec 以概率 $P(w_i) = 1 - \sqrt{\frac{t}{f(w_i)}}$ 丢弃单词 $w_i$ ($t \approx 10^{-5}$)。

### 负采样数量 ($K$)

- **小数据集**: 较大的 K (5-20) 效果更好。
- **大数据集**: 非常小的 K (2-5) 就足够了。
