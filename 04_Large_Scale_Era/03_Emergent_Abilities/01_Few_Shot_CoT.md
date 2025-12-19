[< Go to Parent](README.md)

# Emergent Abilities (Few-Shot & Chain-of-Thought)

## 1. Detailed Description

### Definition

**Emergence** is the phenomenon where quantitative changes (scale) lead to qualitative changes (new abilities).
**Chain-of-Thought (CoT)** is a prompting technique that encourages the model to generate intermediate reasoning steps before the final answer, significantly improving performance on complex tasks.

---

## 2. Advanced Prompting Techniques

### A. Chain-of-Thought (CoT)

- **Zero-shot CoT**: Simply append _"Let's think step by step"_ to the prompt.
- **Manual CoT**: Provide few-shot examples that include the reasoning steps.

> **Q**: Roger has 5 tennis balls. He buys 2 more cans of tennis balls. Each can has 3 tennis balls. How many tennis balls does he have now?
>
> **Standard A**: 11.
>
> **CoT A**: Roger started with 5 balls. 2 cans of 3 balls means $2 \times 3 = 6$ balls. $5 + 6 = 11$. The answer is 11.

### B. Self-Consistency (Majority Voting)

Generating a single CoT path might lead to a hallucinated error.

1.  Sample $k$ different reasoning paths (e.g., $k=40$) using a non-zero temperature.
2.  Take the **Majority Vote** of the final answers.
3.  **Result**: Drastically reduces reasoning errors.

### C. Tree of Thoughts (ToT)

Generalizes CoT to a tree search (BFS/DFS). The model generates multiple "thoughts" (nodes), evaluates them, and backtracks if necessary.

---

## 3. Visual Diagram

```mermaid
graph TD
    subgraph "Standard Prompting"
    Input1[Question] --> Answer1[Final Answer]
    end

    subgraph "Chain of Thought"
    Input2[Question] --> Step1[Reasoning Step 1]
    Step1 --> Step2[Reasoning Step 2]
    Step2 --> Answer2[Final Answer]
    end

    subgraph "Tree of Thoughts"
    Input3[Question] --> Node1[Option A]
    Input3 --> Node2[Option B]
    Node1 --> Leaf1[Dead End]
    Node2 --> Leaf2[Solution]
    end
```
