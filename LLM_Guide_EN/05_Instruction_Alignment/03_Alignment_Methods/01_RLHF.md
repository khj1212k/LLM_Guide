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

![Mermaid Diagram](../../../assets/images/mermaid_4cbbe3ff.png)

---

## 4. Implementation Code (PyTorch)

Logic for **PPO Loss Calculation** (Simplified).

```python
import torch
import torch.nn.functional as F

def ppo_loss(
    logprobs,         # Log prob of selected action (Current Policy)
    old_logprobs,     # Log prob of selected action (Old Policy during rollout)
    advantages,       # GAE Advantages (Computed via Reward Model)
    clip_param=0.2    # Epsilon for clipping (e.g., 0.2)
):
    # 1. Calculate Ratio (pi_theta / pi_old)
    # ratios = exp(log_current - log_old)
    ratios = torch.exp(logprobs - old_logprobs)

    # 2. Surrogate Objective 1: Unclipped
    surr1 = ratios * advantages

    # 3. Surrogate Objective 2: Clipped
    # Clamp ratio between 0.8 and 1.2
    surr2 = torch.clamp(ratios, 1.0 - clip_param, 1.0 + clip_param) * advantages

    # 4. Final Loss: Maximize lower bound (Minimize negative)
    # Take the minimum of the two surrogates (Pessimistic update)
    loss = -torch.min(surr1, surr2).mean()

    return loss

def compute_rewards(reward_model_score, current_logprobs, ref_logprobs, beta=0.1):
    """
    R_total = R_model - beta * KL(current || ref)
    KL approx = log_current - log_ref
    """
    kl_penalty = beta * (current_logprobs - ref_logprobs)
    total_reward = reward_model_score - kl_penalty
    return total_reward
```

---

## 5. Engineering Insights

### Instability of PPO

- **Hyperparameter Sensitivity**: $\beta$ (KL penalty) is critical.
  - If $\beta$ is too low $\to$ **Reward Hacking** (Mode collapse, gibberish output).
  - If $\beta$ is too high $\to$ **No Learning** (Sticks to SFT model).
- **Reward Model Over-optimization**: The RM is a proxy. Optimizing against it too hard leads to "Goodhart's Law" (When a measure becomes a target, it ceases to be a good measure).

### Why use KL Divergence?

- We trust the SFT model's language capabilities (grammar, coherence).
- We want to shift the distributions _slightly_ towards high rewards without breaking the language structure.
