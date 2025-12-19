[< Go to Parent](README.md)

# GPT-4 (OpenAI)

## 1. Detailed Description

### Definition

**GPT-4** is a large-scale multimodal model developed by OpenAI, widely considered the **SOTA (State-of-the-Art)** for general-purpose reasoning as of 2023-2024.

### Key Capabilities

- **Advanced Reasoning**: Scored in the top 10% of the Uniform Bar Exam.
- **Multimodal**: Can analyze images (e.g., explaining a meme, reading a chart) and generate code based on visual inputs.

---

## 2. Architecture Hypotheses

While OpenAI keeps the architecture closed, leakages and research community consensus suggest the following:

### A. Mixture of Experts (MoE)

It is widely believed that GPT-4 is not a single dense model, but a **Mixture of Experts**.

- **Structure**: Approximately **8 experts**, each with ~220B parameters.
- **Total Size**: $\approx 1.8$ Trillion parameters.
- **Inference**: Only 2 experts are active per token, keeping inference cost low ($\approx 2 \times 220B$).

### B. Process Supervision (PRM)

Instead of just rewarding the final answer (Outcome Supervision), GPT-4 likely uses **Process Reward Models (PRMs)**.

- **Method**: The reward model evaluates **each step** of a chain-of-thought.
- **Benefit**: Significantly reduces logic errors in math and coding.

---

## 3. Product Lineup

| Model             | Release  | Context | Feature                                                               |
| :---------------- | :------- | :------ | :-------------------------------------------------------------------- |
| **GPT-4**         | Mar 2023 | 8k/32k  | Initial release. Expensive.                                           |
| **GPT-4 Turbo**   | Nov 2023 | 128k    | Faster, Cheaper, JSON mode.                                           |
| **GPT-4o (Omni)** | May 2024 | 128k    | **Native Multimodal** (Audio/Vision/Text in one). Real-time response. |

### Visual Diagram (MoE Hypothesis)

```mermaid
graph TD
    Input[Token] --> Router[Gating Network]

    subgraph "Expert Layers"
    E1[Expert 1: Coding]
    E2[Expert 2: Literature]
    E3[Expert 3: Math]
    E8[...]
    end

    Router -- "Route to Top-2" --> E1
    Router -- "Route to Top-2" --> E3

    E1 --> Agg[Weighted Sum]
    E3 --> Agg
    Agg --> Output
```
