[< 返回上级](README.md)

# BERT (来自 Transformers 的双向编码器表示)

## 1. 详细描述

### 定义

**BERT** 是 Google 于 2018 年发布的模型。它堆叠了 **Transformer 编码器 (Encoder)** 以理解文本的 **双向 (Bidirectional)** 上下文。

### 历史

- **论文**: "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" (Devlin et al., 2018).
- **影响**: 它建立了“预训练 + 微调”的范式，常被称为 NLP 的 "ImageNet 时刻"。

---

## 2. 工作原理

### A. 输入表示

BERT 结合了三种嵌入：
$$ Input = TokenEmb + SegmentEmb + PosEmb $$

1.  **Token Embeddings**: WordPiece 向量。
2.  **Segment Embeddings**: 区分句子 A 和句子 B。
3.  **Position Embeddings**: 可学习的位置向量。

### B. 预训练目标

#### 1. MLM (掩码语言建模)

一种“完形填空任务”以理解上下文。

- 选择 15% 的 token。
  - 80%: 替换为 `[MASK]`。
  - 10%: 替换为随机单词（噪声）。
  - 10%: 保持原样（为了匹配微调时的分布）。

#### 2. NSP (下一句预测)

预测句子之间的关系。

- 输入: `[CLS] Sent A [SEP] Sent B`
- 目标: 分类 `IsNext` (是下一句) / `NotNext` (不是下一句)。
- _注意_: 后来的模型 (RoBERTa) 证明 NSP 并非必要。

---

## 3. 微调策略

不同任务的输入/输出模式比较：

| 任务                   | 输入                      | 输出                          |
| :--------------------- | :------------------------ | :---------------------------- |
| **情感分析**           | `[CLS] Review`            | `[CLS]` 向量 $\to$ 正面/负面  |
| **问答 (SQuAD)**       | `[CLS] Q [SEP] Paragraph` | 预测段落中的 `Start/End` 索引 |
| **NER (命名实体识别)** | `[CLS] Sentence`          | 对每个 token 向量进行分类     |

### 可视化图表

![Mermaid Diagram](../../../assets/images/mermaid_a0c52c5d.png)

---

## 4. 代码实现 (PyTorch)

**MLM Masking** 的逻辑。

```python
import torch

def mask_tokens(inputs: torch.Tensor, tokenizer, mlm_probability=0.15):
    """
    为掩码语言建模准备 masked tokens 输入/标签: 80% MASK, 10% 随机, 10%以此。
    """
    labels = inputs.clone()

    # 1. 创建掩码数组
    probability_matrix = torch.full(labels.shape, mlm_probability)

    # 特殊 token (CLS, SEP, PAD) 不应被 mask
    special_tokens_mask = [
        tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True)
        for val in labels.tolist()
    ]
    probability_matrix.masked_fill_(torch.tensor(special_tokens_mask, dtype=torch.bool), value=0.0)

    # 2. 采样 mask 索引
    masked_indices = torch.bernoulli(probability_matrix).bool()
    labels[~masked_indices] = -100  # 我们只计算 masked tokens 的损失

    # 80% 替换为 [MASK]
    indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
    inputs[indices_replaced] = tokenizer.convert_tokens_to_ids(tokenizer.mask_token)

    # 10% 替换为随机单词
    indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
    random_words = torch.randint(len(tokenizer), labels.shape, dtype=torch.long)
    inputs[indices_random] = random_words[indices_random]

    # 剩余 10% 保持原样 (但标记为需要计算损失)

    return inputs, labels
```

---

## 5. Engineering Insights

### 预训练成本

- BERT-Large 在 64 个 TPU 上训练了 4 天。
- **Batch Size 很重要**: BERT 使用大 Batch Size (256 序列 $\times$ 512 tokens = 128k tokens/步)。大 Batch 能稳定 Transformer 的梯度。

### 表示的各向异性 (Anisotropy)

- **各向异性问题**: BERT 嵌入倾向于占据向量空间中的一个狭窄圆锥体（分布不均匀）。
- 这意味着两个随机单词之间的 `余弦相似度` 通常很高（例如 0.9），使得原始 BERT 嵌入（未经微调）在语义搜索中表现不佳。
- **解决方案**: 使用 **SimCSE** 或 **Sentence-BERT** (对比学习) 来修复分布。
