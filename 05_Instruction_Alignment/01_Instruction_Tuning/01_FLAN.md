[< Go to Parent](README.md)

# FLAN (Finetuned Language Models)

## 1. Detailed Description

### Definition

**FLAN** (Finetuned Language Net) is a Google research project demonstrating that fine-tuning a model on a collection of datasets phrased as instructions significantly improves **Zero-shot** performance on **unseen tasks**.

### History

- **Paper**: "Finetuned Language Models Are Zero-Shot Learners" (Wei et al., ICLR 2022).
- **Impact**: It popularized **Instruction Tuning**, showing that scale isn't the only way to improve generality.

### Key Characteristics

- **Instruction Templates**: Converts standard NLP tasks (Translation, QA, NLI) into natural language instructions.
- **Unseen Task Generalization**: Training on tasks A, B, and C allows the model to perform task D without ever seeing it.

---

## 2. FLAN vs InstructGPT

| Feature         | FLAN (Instruction Tuning)               | InstructGPT (RLHF)                |
| :-------------- | :-------------------------------------- | :-------------------------------- |
| **Data Source** | Academic Datasets (SQuAD, MNLI, etc.)   | Human-written Prompts & Feedback  |
| **Objective**   | Supervised Fine-Tuning (SFT)            | Reinforcement Learning (PPO)      |
| **Goal**        | Solves NLP tasks (QA, Translation) well | Solves open-ended Chat, alignment |
| **Nature**      | **Task Generalization**                 | **Preference Alignment**          |

---

## 3. Data Construction (Templates)

FLAN wraps existing datasets into templates.

**Source**: Premise (P), Hypothesis (H).

- **Template 1**: "Premise: {P}. Hypothesis: {H}. Does the hypothesis follow from the premise?" $\to$ "Yes/No"
- **Template 2**: "Read this: {P}. Is {H} true?" $\to$ "True/False"
- **Template 3**: "Based on {P}, can we conclude {H}?"

By seeing thousands of such patterns, the model learns the _concept_ of "following instructions" rather than just memorizing specific task formats.

### Visual Diagram

```mermaid
graph TD
    Raw[Raw Datasets\n(Translation, QA, Logic)] --> Templates[Template Engineering\n(Add Instructions)]
    Templates --> Tasks[Instruction Tuining Datasets]
    Tasks --> LLM[Pre-trained LLM]
    LLM -- Fine-tuning --> FLAN[FLAN Model]
    FLAN --> Unseen[Perform Unseen Tasks]
```
