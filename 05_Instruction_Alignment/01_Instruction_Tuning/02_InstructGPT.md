[< Go to Parent](README.md)

# InstructGPT

## 1. Detailed Description

### Definition

**InstructGPT** is a model by OpenAI that aligns GPT-3 with human intent using **RLHF (Reinforcement Learning from Human Feedback)**. It is the direct predecessor to **ChatGPT**.

### History

- **Paper**: "Training language models to follow instructions with human feedback" (Ouyang et al., NeurIPS 2022).
- **Significance**: It shifted the focus from "Next Token Prediction" to "Helpful, Honest, and Harmless" alignment, establishing the modern LLM training pipeline.

---

## 2. The 3-Step Training Pipeline

### Step 1: SFT (Supervised Fine-Tuning)

- **Data**: Human-written prompts and ideal demonstrations (~13k).
- **Process**: Fine-tune GPT-3 using standard supervised learning.
- **Outcome**: A model that mimics human writing style but lacks preference ranking capabilities.

### Step 2: Reward Modeling (RM)

- **Data**: Model generates multiple outputs ($A, B, C, D$) for a prompt. Humans rank them ($D > C > A > B$). (~33k prompts).
- **Process**: Train a Reward Model to predict a scalar score $r_\theta(x, y)$ that matches human ranking.
- **Loss**:
  $$ loss(\theta) = - \mathbb{E} [\log(\sigma(r_\theta(x, y_w) - r_\theta(x, y_l)))] $$
    (Maximize margin between Winner $y_w$ and Loser $y_l$).

### Step 3: PPO (Proximal Policy Optimization)

- **Data**: New prompts without labels (~31k).
- **Process**: Optimize the policy to maximize the RM's score using Reinforcement Learning (PPO).
- **Constraint**: Add a KL Divergence penalty to prevent the model from drifting too far from the SFT model.

---

## 3. Visual Diagram

```mermaid
graph TD
    subgraph Step1_SFT
    Human[Human Demonstrations] --> SFT[Train SFT Model]
    end

    subgraph Step2_RM
    SFT_Out[Multiple Outputs] --> Rank[Human Ranking A>B>C]
    Rank --> TrainRM[Train Reward Model]
    end

    subgraph Step3_RL
    Step3_Prompt[New Prompts] --> Policy[Policy Model]
    Policy --> Output
    Output --> RM_Score[Reward Model Score]
    RM_Score --> PPO[PPO Update]
    end

    SFT --> Policy
    TrainRM --> RM_Score
```
