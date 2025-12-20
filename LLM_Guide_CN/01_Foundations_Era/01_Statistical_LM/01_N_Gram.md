[< 返回上级](README.md)

# N-Gram 语言模型 (Language Model)

## 1. 详细描述

### 定义

**N-Gram 模型** 是一种基于概率的语言模型，它根据前 $N-1$ 个单词的出现概率来预测序列中的下一个单词。它计算的是“给定前 $N-1$ 个单词，当前单词出现的概率”。

### 历史

- **起源**: 源于 **Claude Shannon (香农)** 在信息论 (1948) 方面的工作。
- **应用**: 在深度学习出现之前，它是语音识别、机器翻译和拼写纠错的核心算法。

### 主要特征

- **马尔可夫假设 (Markov Assumption)**: 它假设一个单词的出现概率**仅**取决于前 $N-1$ 个单词，而不是整个历史。
- **简单性**: 实现非常简单，仅依赖于频率计数。
- **局限性**:
  - **稀疏性 (Sparsity)**: 如果一个 N-gram 从未在训练数据中出现过，其概率为 0（通过平滑技术解决）。
  - **长距离依赖 (Long-term Dependency)**: 无法捕捉窗口大小 $N$ 之外的上下文。

---

## 2. 工作原理

### A. 数学公式

目标是使用**概率链式法则**计算句子 $W = w_1, w_2, ..., w_n$ 的联合概率：
$$ P(w*1, ..., w_n) = \prod*{i=1}^{n} P(w*i | w_1, ..., w*{i-1}) $$

应用**马尔可夫假设**，我们将上下文限制为 $N-1$，从而近似为：
$$ P(w*i | w_1, ..., w*{i-1}) \approx P(w*i | w*{i-N+1}, ..., w\_{i-1}) $$

### B. 最大似然估计 (MLE)

我们通过计算语料库中的出现次数来估计概率：
$$ P(w*n | w*{n-N+1}^{n-1}) = \frac{\text{Count}(w*{n-N+1}^{n-1}, w_n)}{\text{Count}(w*{n-N+1}^{n-1})} $$
_（分子：完整 N-gram 的计数 / 分母：上下文前缀的计数）_

---

## 3. 流程示例 (Trigram, N=3)

**场景**: 预测 "I love" 之后的单词。

- **语料库计数**:
  - "I love apple": 10
  - "I love natural": 5
  - "I love coding": 3
  - "I love": 总计 20

**计算**:

1.  $P(\text{apple} | \text{I, love}) = 10 / 20 = 0.5$
2.  $P(\text{natural} | \text{I, love}) = 5 / 20 = 0.25$
3.  $P(\text{coding} | \text{I, love}) = 3 / 20 = 0.15$

**结果**: 预测 **"apple"** (概率最高)。

### 可视化图表

![Mermaid Diagram](../../../assets/images/mermaid_c786a4a1.png)

---

## 4. 代码实现 (Python)

使用 Python `dict` 实现的一个简单 Bigram (N=2) 模型。

```python
from collections import defaultdict

class BigramModel:
    def __init__(self):
        self.counts = defaultdict(int)
        self.context_counts = defaultdict(int)

    def train(self, corpus):
        # 1. 计算频率 (MLE)
        for sentence in corpus:
            tokens = sentence.split()
            for i in range(len(tokens) - 1):
                w_curr, w_next = tokens[i], tokens[i+1]
                self.counts[(w_curr, w_next)] += 1
                self.context_counts[w_curr] += 1

    def predict(self, word):
        # 2. 计算概率
        candidates = {}
        total = self.context_counts[word]
        if total == 0:
            return None

        for (w_curr, w_next), count in self.counts.items():
            if w_curr == word:
                candidates[w_next] = count / total

        # 返回概率最高的下一个单词
        return max(candidates, key=candidates.get)

# 用法
data = ["I love apple", "I love natural", "I love coding"]
model = BigramModel()
model.train(data)

print(f"Next word after 'I': {model.predict('I')}")   # 输出: 'love'
print(f"Next word after 'love': {model.predict('love')}") # 输出: 'apple' (加权后为 10/18)
```

---

## 5. 工程见解

### 为什么 N-Gram 会失败？

1.  **稀疏性 (零概率)**:
    - 如果 "I love **zebra**" 从未在训练中出现，$P(\text{zebra}|\text{love}) = 0$。
    - **修复**: 使用 **平滑 (Smoothing)** 技术（如 Laplace +1, Kneser-Ney）为未见过的事件添加极小的计数。
2.  **内存爆炸**:
    - 随着 $N$ 的增加（Trigram $\to$ 4-gram），参数空间呈指数级增长 ($|V|^N$)。
    - 这使得在神经网络出现之前，几乎不可能捕捉长上下文（例如 $N=10$）。
