[< Go to Parent](README.md)

# RLHF (Reinforcement Learning from Human Feedback)

## 1. Detailed Description

### Definition

**RLHF** is a methodology that optimizes language models using reinforcement learning with rewards derived from human preferences.

### Key Ideas

- **Non-differentiable Feedback**: Human judgment ("This looks good") cannot be backpropagated directly. We train a **Reward Model** to approximate this judgment.
- **Alignment Tax**: Optimizing for human preferences might slightly degrade performance on standard NLP benchmarks (e.g., calibration).

---

## 2. PPO Objective Function

The objective function maximize reward while penalizing deviation from the reference (SFT) model:

$$ \text{maximize } \mathbb{E}_{(x, y) \sim \pi_{\phi}^{RL}} [r_\theta(x, y) - \beta \log \frac{\pi_{\phi}^{RL}(y|x)}{\pi^{SFT}(y|x)}] $$

1.  **$r_\theta(x, y)$ (Reward)**: Score from the Reward Model.
2.  **KL Penalty term**: $\log (\pi^{RL} / \pi^{SFT})$.
    - Measures **KL Divergence** between the current policy and the initial SFT policy.
    - Prevents **Reward Hacking** (generating nonsensical text that tricks the reward model).
    - $\beta$: Controls the strength of this constraint.

---

## 3. Training Flow

1.  **Rollout**: Generate response $y$ from prompt $x$.
2.  **Evaluate**: Get reward $R$ from Reward Model.
3.  **Advantage**: Compute generalized advantage (GAE).
4.  **Update**: Update weights using PPO (with clipping).

```mermaid
graph LR
    Env[Environment\n(Prompts)] --> Policy
    Policy -- Action (Text) --> RM[Reward Model]
    RM -- Reward --> Algorithm[PPO / TRPO]
    Algorithm -- Policy Update --> Policy

    Comparison[KL Divergence] -- Penalty --> Algorithm
    InitModel[Initial SFT Model] --> Comparison
```
