[< 返回上级](README.md)

# 分词 (Tokenization: BPE & Subword)

## 1. 详细描述

### 定义

**分词 (Tokenization)** 是将文本分解为模型所需的更小单元 (Tokens) 的过程。现代 LLM 使用 **子词分词 (Subword Tokenization)**，它平衡了词级分词的效率和字符级分词的灵活性。

### 主要特征

- **OOV (未登录词) 解决**: 通过将未知单词分解为已知的子词来处理（例如：`athleisure` $\to$ `ath` + `leisure`）。
- **压缩**: 将高频词表示为单个 token，将稀有词表示为多个 token，从而优化压缩文本。

---

## 2. 算法 (BPE)

### A. BPE (字节对编码)

被 **GPT-2, GPT-3, LLaMA** 使用。它迭代合并最频繁的相邻字符对。

**合并算法步骤**:

1.  **初始化**: 将所有单词拆分为字符。添加单词结束符 `</w>`。
    - 语料: `hug</w>` (10), `pug</w>` (5), `pun</w>` (12), `bun</w>` (4)
    - 词表: `h, u, g, p, n, b, </w>`
2.  **统计成对 (Count Pairs)**:
    - `u, g`: 10 + 5 = 15
    - `u, n`: 12 + 4 = 16 (最频繁!)
    - `h, u`: 10 ...
3.  **合并**: 合并 `(u, n)` $\to$ `un`。
    - 词表更新: 添加 `un`。
    - 语料更新: `h, u, g` $\to$ `p, un</w>`, `b, un</w>`。
4.  **重复**: 继续直到词表大小达到限制（例如 32k, 50k）。

### B. Byte-Level BPE (BBPE)

GPT-2 引入此方法以处理 **任何 Unicode 字符**。

- 它不是在 Unicode 字符（数量巨大，>100k）上运行 BPE，而是在 **字节 (Bytes)**（UTF-8 二进制，大小 256）上运行。
- 确保可以为任何语言或表情符号构建有意义的 token，而无需 `<UNK>` token。

---

## 3. 对比

| 算法              | 基本单元  | 合并标准 | 用于                    |
| :---------------- | :-------- | :------- | :---------------------- |
| **BPE**           | 字符      | 频率     | GPT-2/3, LLaMA, RoBERTa |
| **WordPiece**     | 字符      | 似然度   | BERT, DistilBERT        |
| **SentencePiece** | 字节/字符 | 对数似然 | T5, ALBERT (语言无关)   |
| **Unigram**       | 子词      | 概率下降 | SentencePiece 默认      |

### 可视化图表

![Mermaid Diagram](../../../assets/images/mermaid_f9a2f4ee.png)

---

## 4. 代码实现 (Python)

**BPE 合并** 逻辑的最小实现。

```python
import collections

def get_stats(vocab):
    pairs = collections.defaultdict(int)
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[symbols[i], symbols[i+1]] += freq
    return pairs

def merge_vocab(pair, v_in):
    v_out = {}
    bigram = ' '.join(pair)
    replacement = ''.join(pair)

    for word in v_in:
        # 用 "un" 替换 "u n"
        w_out = word.replace(bigram, replacement)
        v_out[w_out] = v_in[word]
    return v_out

# 初始语料 (词频)
# 'h u g </w>' : 10
vocab = {'h u g </w>': 10, 'p u g </w>': 5, 'p u n </w>': 12, 'b u n </w>': 4}

num_merges = 10
for i in range(num_merges):
    pairs = get_stats(vocab)
    if not pairs:
        break
    best = max(pairs, key=pairs.get)
    vocab = merge_vocab(best, vocab)
    print(f"Merge #{i+1}: {best} -> {''.join(best)}")
```

---

## 5. Engineering Insights

### 词表大小权衡

- **小词表 (如 30k)**: 嵌入矩阵参数更少，但序列变得更长（更多拆分）。每个 Epoch 训练更慢。
- **大词表 (如 100k - GPT-4)**: 序列更短（高效压缩），但嵌入矩阵巨大 ($100k \times 4096 \approx 400MB$)。
- **多语言支持**: LLaMA-3 将词表增加到 128k，以更好地支持非英语语言（减少韩语等的序列长度）。

### Padding & Special Tokens

- 务必小心处理 `<PAD>`, `<BOS>`, `<EOS>`。
- 一个常见的 Bug 是错误地 Mask 掉了 Padding token，经常导致 `NaN` Loss。
