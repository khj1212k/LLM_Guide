[< 返回上级](README.md)

# 高级 RAG (Advanced RAG)

## 1. 详细描述

### 定义

**高级 RAG** 在检索之前、期间和之后引入优化模块，以克服 Naive RAG 的局限性（低精度、糟糕的上下文处理）。

---

## 2. 关键模块

### A. 混合搜索 (检索前 / 检索)

结合了 **关键字搜索 (BM25)** 和 **语义搜索 (向量)** 的优势。

- **BM25**: 擅长精确匹配（名称、产品代码）。
- **向量**: 擅长概念匹配。
- **算法**: **RRF (倒数排名融合)** 结合了两个排名列表。
  $$ \text{RRF score}(d) = \sum \frac{1}{k + rank(d)} $$

### B. 重排序 (检索后)

为了速度和准确性的两阶段过程。

1.  **检索**: 使用快速的双编码器 (向量搜索) 获取 50 个候选者。
2.  **重排序**: 使用高度准确的 **交叉编码器 (Cross-Encoder)**（同时看到查询和文档的类 BERT 模型）对 50 个候选者进行评分并重新排序。选取 Top-5。

### C. 查询转换

- **多查询 (Multi-Query)**: 将用户查询扩展为 3-5 个变体，以覆盖不同的搜索角度。
- **HyDE (假设文档嵌入)**: 生成一个假的“理想答案”，并搜索与该答案相似的文档。

---

## 3. 对比

| 阶段       | Naive RAG  | 高级 RAG               |
| :--------- | :--------- | :--------------------- |
| **搜索**   | 仅向量     | **混合 (BM25 + 向量)** |
| **过滤**   | Top-K 分数 | **交叉编码器重排序**   |
| **上下文** | 原始块     | **父文档 / 摘要**      |

![Mermaid Diagram](../../../assets/images/mermaid_1832cf03.png)

---

## 4. 实现逻辑

混合搜索中使用的 **倒数排名融合 (RRF)** 逻辑。

```python
def reciprocal_rank_fusion(list_bm25, list_vector, k=60):
    """
    结合两个排名列表 (BM25 和 向量搜索)。
    """
    scores = {}

    # 处理 BM25 列表
    for rank, doc_id in enumerate(list_bm25):
        if doc_id not in scores: scores[doc_id] = 0
        scores[doc_id] += 1 / (k + rank)

    # 处理 向量 列表
    for rank, doc_id in enumerate(list_vector):
        if doc_id not in scores: scores[doc_id] = 0
        scores[doc_id] += 1 / (k + rank)

    # 按累积得分排序
    sorted_docs = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return sorted_docs
```

---

## 5. Engineering Insights

### 双编码器 vs 交叉编码器

- **双编码器 (向量 DB)**: 快 ($O(N)$ 点积)。分别计算查询和文档的向量。缺乏“交互”理解。
- **交叉编码器 (重排序器)**: 慢 ($O(N)$ 推理次数)。将 `[CLS] Query [SEP] Doc` 作为输入。极其准确但计算量大。
- **管道**: 使用双编码器获取 Top-50 候选者，然后使用交叉编码器重排序 Top-5。

### HyDE 的现实

- **优点**: 非常适合词汇不匹配的零样本检索（例如，通俗术语的医学查询）。
- **缺点**: 延迟加倍（1 次 LLM 生成 + 1 次检索 + 1 次 LLM 最终回答）。此外，如果假设文档是幻觉，检索将完全失败。
