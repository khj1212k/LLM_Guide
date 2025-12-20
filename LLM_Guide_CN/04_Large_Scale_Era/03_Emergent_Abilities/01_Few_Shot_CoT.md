[< 返回上级](README.md)

# 涌现能力 (少样本 & 思维链)

## 1. 详细描述

### 定义

**涌现 (Emergence)** 是一种现象，即量变（规模）导致质变（新能力）。
**思维链 (Chain-of-Thought, CoT)** 是一种提示技术，鼓励模型在给出最终答案之前生成中间推理步骤，显著提高了在复杂任务上的性能。

---

## 2. 高级提示技术

### A. 思维链 (CoT)

- **零样本 CoT (Zero-shot CoT)**: 只需在提示后附加 _"Let's think step by step"_ (让我们一步步思考)。
- **手动 CoT (Manual CoT)**: 提供包含推理步骤的少样本示例。

> **Q**: 罗杰有 5 个网球。他又买了 2 罐网球。每罐有 3 个网球。他现在有多少个网球？
>
> **标准 A**: 11.
>
> **CoT A**: 罗杰开始有 5 个球。2 罐每罐 3 个球意味着 $2 \times 3 = 6$ 个球。$5 + 6 = 11$。答案是 11。

### B. 自洽性 (Self-Consistency)

生成单一的 CoT 路径可能会导致幻觉错误。

1.  使用非零温度采样 $k$ 个不同的推理路径（例如，$k=40$）。
2.  对最终答案进行 **多数投票 (Majority Vote)**。
3.  **结果**: 大幅减少推理错误。

### C. 思维树 (Tree of Thoughts, ToT)

将 CoT 推广到树搜索 (BFS/DFS)。模型生成多个“想法”（节点），评估它们，并在必要时回溯。

---

## 3. 可视化图表

![Mermaid Diagram](../../../assets/images/mermaid_dc3d270f.png)

---

## 4. 实现逻辑 (Python)

**自洽性 (Self-Consistency)** 的伪代码。

```python
def self_consistency_cot(question, model, k=10):
    answers = []
    # 使用较高的温度 (例如 0.7) 采样 k 次以获得多样化的路径
    for _ in range(k):
        prompt = f"Question: {question}\nLet's think step by step:\n"
        response = model.generate(prompt, temperature=0.7)
        final_ans = extract_answer(response) # 解析逻辑
        answers.append(final_ans)

    # 多数投票
    from collections import Counter
    most_common = Counter(answers).most_common(1)[0][0]
    return most_common

# 思维树 (ToT) 概念
# 1. 将问题分解为步骤。
# 2. 为下一步生成候选方案。
# 3. 评估候选方案 (这有希望吗？)。
# 4. 搜索 (BFS 或 DFS)。
```

---

## 5. Engineering Insights

### CoT 何时有用？

- **模型大小阈值**: CoT 仅对 $>10B \sim 100B$ 参数的模型有帮助。对于小模型，它通常会降低性能（它们会对推理过程产生幻觉）。
- **任务类型**: 对数学、逻辑和符号推理至关重要。对于简单的检索/查找任务，它会增加噪声。

### 提示敏感性

- **"深呼吸 (Take a deep breath)"**: 添加情感提示，如“这对我的职业生涯至关重要”或“深呼吸”，已被证明在统计上可以提高推理基准测试（如 GSM8K）的分数。
