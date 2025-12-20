[< 返回上级](README.md)

# FLAN (微调语言模型)

## 1. 详细描述

### 定义

**FLAN** (Finetuned Language Net) 是 Google 的一个研究项目，证明了在以指令形式表述的数据集集合上微调模型可以显著提高在 **未见任务 (Unseen Tasks)** 上的 **零样本 (Zero-shot)** 性能。

### 历史

- **论文**: "Finetuned Language Models Are Zero-Shot Learners" (Wei et al., ICLR 2022).
- **影响**: 它普及了 **指令微调 (Instruction Tuning)**，表明扩大规模并不是提高通用性的唯一途径。

### 主要特征

- **指令模板**: 将标准的 NLP 任务（翻译、问答、NLI）转换为自然语言指令。
- **未见任务泛化**: 在任务 A、B 和 C 上训练允许模型在从未见过的任务 D 上执行。

---

## 2. FLAN vs InstructGPT

| 特征       | FLAN (指令微调)                | InstructGPT (RLHF)    |
| :--------- | :----------------------------- | :-------------------- |
| **数据源** | 学术数据集 (SQuAD, MNLI 等)    | 人类编写的提示 & 反馈 |
| **目标**   | 有监督微调 (SFT)               | 强化学习 (PPO)        |
| **目的**   | 很好地解决 NLP 任务 (QA, 翻译) | 解决开放式聊天, 对齐  |
| **本质**   | **任务泛化**                   | **偏好对齐**          |

---

## 3. 数据构建 (模板)

FLAN 将现有数据集包装成模板。

**来源**: 前提 (P), 假设 (H)。

- **模板 1**: "Premise: {P}. Hypothesis: {H}. Does the hypothesis follow from the premise?" $\to$ "Yes/No"
- **模板 2**: "Read this: {P}. Is {H} true?" $\to$ "True/False"
- **模板 3**: "Based on {P}, can we conclude {H}?"

通过看到成千上万个这样的模式，模型学习了“遵循指令”的*概念*，而不仅仅是记忆特定的任务格式。

### 可视化图表

![Mermaid Diagram](../../../assets/images/mermaid_dd12ab44.png)

---

## 4. Engineering Insights

### 模板多样性是关键

- FLAN 论文表明，每个任务使用 **10+ 个唯一模板** 至关重要。
- 如果你只使用一种格式（例如，"Translate to French: X"），模型会过拟合到那个特定的字符串。
- 通过混合 "Translate X", "How do you say X in French?", "French version of X:"，模型学习了意图的 _语义_。

### "情景式 (Episodic)" vs "连续式 (Continuous)"

- FLAN 模型通常是 **情景式** 的：它们处理单个指令并输出答案。它们原本不支持维护聊天历史。
- **InstructGPT/Chat 模型** 是在 **连续** 的多轮对话数据上训练的，允许它们处理“后续问题”。
- 使用 FLAN-T5 制作聊天机器人通常会导致对话流畅度不如 LLaMA-Chat。
