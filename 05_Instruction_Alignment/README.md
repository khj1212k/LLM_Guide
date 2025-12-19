[< Back to Root](../README.md)

# 05. Instruction Tuning & Alignment

A pre-trained model (Base Model) is just a "Next Token Predictor". It completes sentences but doesn't necessarily follow instructions. Alignment turns it into a helpful assistant.

## 1. Instruction Tuning (SFT)

- **Supervised Fine-Tuning (SFT)**: Fine-tuning the base model on datasets of (Instruction, Response) pairs.
- **FLAN**: "Finetuned Language Models are Zero-Shot Learners". Showed that SFT across many tasks generalizes to unseen tasks.
- **Dataset Example**:
  - _Input_: "Translate to Korean: Hello."
  - _Target_: "안녕하세요."

## 2. Human Alignment (RLHF)

- **Reinforcement Learning from Human Feedback**: The "Secret Sauce" of ChatGPT.
- **Steps**:
  1.  **SFT**: Train a base instruction model.
  2.  **Reward Model (RM)**: Train a model to predict human preference (Rank output A > output B).
  3.  **PPO (Proximal Policy Optimization)**: Use RL to optimize the LLM to maximize the score from the Reward Model.

## 3. DPO (Direct Preference Optimization)

- **Concept**: Solves the RLHF problem _without_ a separate Reward Model or PPO (which is unstable).
- **Mechanism**: Optimizes the policy directly on preference data using a simple classification loss (Cross Entropy).
- **Impact**: Much faster and more stable training (used in Zephyr, Mistral-Instruct).

---

## The Alignment Pipeline

```mermaid
graph TD
    Base[Base Model\n(Pre-trained)] --> SFT[SFT Step\n(Instruction Tuning)]
    SFT --> SFT_Model[SFT Model]

    subgraph "RLHF Phase"
    SFT_Model --> Generate[Generate Comparisons]
    Generate --> Rank[Human Ranking]
    Rank --> RM[Train Reward Model]
    RM --> PPO[Optimize Policy (PPO)]
    end

    PPO --> chatGPT[Aligned Model]

    subgraph "DPO Shortcut"
    SFT_Model -- Preference Data --> DPO[DPO Training]
    DPO --> chatGPT
    end
```
