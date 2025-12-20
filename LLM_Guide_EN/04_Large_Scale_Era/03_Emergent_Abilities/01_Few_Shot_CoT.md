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

![Mermaid Diagram](../../../assets/images/mermaid_dc3d270f.png)

---

## 4. Implementation Logic (Python)

Pseudocode for **Self-Consistency**.

```python
def self_consistency_cot(question, model, k=10):
    answers = []
    # Sample k times with higher temperature (e.g., 0.7) to get diverse paths
    for _ in range(k):
        prompt = f"Question: {question}\nLet's think step by step:\n"
        response = model.generate(prompt, temperature=0.7)
        final_ans = extract_answer(response) # Parsing logic
        answers.append(final_ans)

    # Majority Vote
    from collections import Counter
    most_common = Counter(answers).most_common(1)[0][0]
    return most_common

# Tree of Thoughts (ToT) Concept
# 1. Decompose problem into steps.
# 2. Generate candidates for next step.
# 3. Evaluate candidates (Is this promising?).
# 4. Search (BFS or DFS).
```

---

## 5. Engineering Insights

### When does CoT help?

- **Model Size Threshold**: CoT only helps for models $>10B \sim 100B$ parameters. For small models, it often degrades performance (they hallucinate the reasoning).
- **Task Type**: Essential for Math, Logic, and Symbolic Reasoning. Adds noise for simple retrieval/lookup tasks.

### Prompt Sensitivity

- **"Take a deep breath"**: Adding emotional prompts like "It is critical for my career" or "Take a deep breath" has been shown to statistically improve scores on reasoning benchmarks (e.g., GSM8K).
