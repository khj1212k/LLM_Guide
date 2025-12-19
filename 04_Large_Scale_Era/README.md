[< Back to Root](../README.md)

# 04. Large Scale Era (Scaling Laws)

With the release of **GPT-3** (175B parameters), the focus shifted to "Scaling". Researchers discovered that bigger is not just better—it's different.

## 1. Scaling Laws

- **Kaplan et al. (2020)**: Performance improves as a power law with Model Size ($N$), Dataset Size ($D$), and Compute ($C$).
- **Chinchilla (Hoffmann et al., 2022)**: Proved that most previous models (like GPT-3) were _undertrained_.
  - **Optimality Rule**: For every parameter increase, training tokens should increase proportionally.
  - **Formula**: optimal training tokens $\approx 20 \times$ parameters. (e.g., LLaMA 7B needs $\approx 140B+$ tokens).

## 2. Emergent Abilities

- **Definition**: Capabilities that are not present in smaller models but appear "suddenly" at a certain scale (e.g., $>10B$ params).
- **Examples**:
  - **Few-Shot Learning**: Can solve tasks with just 1-3 examples in the prompt (Meta-Learning).
  - **Chain-of-Though (CoT)**: Ability to reason step-by-step.
  - **Arithmetic & Coding**: Complex logical reasoning.

---

## Visualization

```mermaid
graph LR
    Sub10B[Small Models\n(<10B)] -- Scaling --> Emergence{Emergent Phase}
    Emergence --> CoT[Chain of Thought]
    Emergence --> FewShot[Few-Shot Learning]
    Emergence --> Code[Code Generation]
```
