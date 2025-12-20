[< 返回上级](README.md)

# Naive RAG (检索增强生成)

## 1. 详细描述

### 定义

**RAG** 是一种为 LLM 提供“开卷考试”能力的技术。通过从外部向量数据库检索相关信息并将其注入到提示中，它减少了幻觉，并使模型能够在无需重新训练的情况下访问私有或最新的数据。

### 历史

- **论文**: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (Lewis et al., Meta, 2020).
- **标准**: 它已成为企业级 LLM 应用程序的标准架构。

---

## 2. 逐步架构

### 步骤 1: 索引 (分块 & 嵌入)

文档 (PDF, Web) 被分割成更小的片段，称为 **块 (Chunks)**。

- **固定大小分块**: 按字符数分割（例如 500 个字符）。速度快，但可能会打断句子。
- **语义分块**: 根据意义变化进行分割。更准确，但计算成本高。
- **嵌入 (Embedding)**: 将块转换为向量（例如，通过 OpenAI text-embedding-ada-002）并存储在 **向量数据库 (Vector DB)** (Pinecone, Milvus) 中。

### 步骤 2: 检索 (Retrieval)

当用户提出问题时：

1.  将问题转换为向量。
2.  使用 **余弦相似度 (Cosine Similarity)** 找到 Top-K ($K \approx 3~5$) 最相似的块。

### 步骤 3: 生成 (Generation)

构建提示：

> "Context: [Retrieved Chunks]
> User Question: [Question]
> Answer the question based ONLY on the context."

---

## 3. Naive RAG 的局限性

- **低精度**: 如果查询关键字在语义上不匹配，简单的向量搜索可能会检索到不相关的文档。
- **上下文限制**: 无法将无限的文档填入提示中。
- **迷失中间 (Lost in the Middle)**: LLM 经常忽略长上下文中间的信息。

![Mermaid Diagram](../../../assets/images/mermaid_f2a08431.png)

---

## 4. 代码实现 (Python)

最小化的 **LangChain 风格检索器** 逻辑。

```python
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class NaiveRetriever:
    def __init__(self, documents, embedding_model):
        self.documents = documents
        self.embedding_model = embedding_model
        # 预计算文档嵌入 (索引)
        self.doc_vectors = self.embedding_model.encode(documents)

    def retrieve(self, query, k=3):
        # 1. 嵌入查询
        query_vec = self.embedding_model.encode([query])

        # 2. 向量搜索 (余弦相似度)
        scores = cosine_similarity(query_vec, self.doc_vectors)[0]

        # 3. 获取 Top-K 索引
        top_k_indices = np.argsort(scores)[::-1][:k]

        return [self.documents[i] for i in top_k_indices]

def generate_rag_prompt(query, retriever):
    context_docs = retriever.retrieve(query)
    context_str = "\n".join(context_docs)

    prompt = f"""
    Context:
    {context_str}

    Question: {query}
    Answer based on the context above:
    """
    return prompt
```

---

## 5. Engineering Insights

### 分块策略至关重要

- **简单分割**: 按 500 个字符分割通常会失败，因为它会将句子切成两半。
- **RecursiveCharacterTextSplitter**: 标准做法。尝试按 `\n\n`，然后 `\n`，然后空格 ` ` 分割。保持语义单元完整。
- **重叠 (Overlap)**: 始终在块之间执行重叠（例如 50 个 token），以保留边界处的上下文。

### 确定 K (多少个块？)

- 太少 ($K=1$): 丢失信息。
- 太多 ($K=20$): “迷失中间”现象（LLM 忘记中间上下文）+ 高延迟 + 高成本。
- **最佳点**: 对于标准块（512 tokens），通常 $K=3 \sim 5$。
