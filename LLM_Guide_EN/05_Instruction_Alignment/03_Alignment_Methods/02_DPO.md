[< Go to Parent](README.md)

# DPO (Direct Preference Optimization)

## 1. Detailed Description

### Definition

**DPO** is an efficient alignment technique that optimizes the policy directly on preference data **without** a separate Reward Model or PPO loop.

### History

- **Paper**: "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (Rafailov et al., NeurIPS 2023).
- **Core Insight**: The optimal policy of the RLHF objective can be solved in closed form. We can rewrite the reward term using only the policy probabilities.

---

## 2. Operating Principle

### A. Derivation

The optimal reward $r(x, y)$ relates to the optimal policy $\pi^*$ as:
$$ r(x, y) = \beta \log \frac{\pi^\*(y|x)}{\pi\_{ref}(y|x)} + Z(x) $$

### B. DPO Loss Function

Substituting the above into the Bradley-Terry preference model yields the DPO loss:

$$ L*{DPO}(\pi*\theta; \pi*{ref}) = - \mathbb{E}*{(x, y*w, y_l) \sim D} \left[ \log \sigma \left( \beta \log \frac{\pi*\theta(y*w|x)}{\pi*{ref}(y*w|x)} - \beta \log \frac{\pi*\theta(y*l|x)}{\pi*{ref}(y_l|x)} \right) \right] $$

- **Interpretation**:
  - Increase the likelihood of the **Winner** ($y_w$) relative to the Ref model.
  - Decrease the likelihood of the **Loser** ($y_l$) relative to the Ref model.
  - The $\beta$ term implicitly handles the KL divergence constraint.

---

## 3. RLHF vs DPO Comparison

| Feature         | RLHF (PPO)                                      | DPO                                             |
| :-------------- | :---------------------------------------------- | :---------------------------------------------- |
| **Complexity**  | **High** (4 Models: Policy, Ref, Reward, Value) | **Low** (2 Models: Policy, Ref)                 |
| **Stability**   | Unstable (Hyperparams sensitivity)              | **Stable** (Converges like supervised learning) |
| **Performance** | State-of-the-art (GPT-4)                        | Comparable / Better on open models              |

![Mermaid Diagram](../../../assets/images/mermaid_f687e2c1.png)

---

## 4. Implementation Code (PyTorch)

The exact **DPO Loss** function.

```python
import torch
import torch.nn.functional as F

def dpo_loss(
    policy_chosen_logps,    # Log prob of "Winner" response (Policy)
    policy_rejected_logps,  # Log prob of "Loser" response (Policy)
    ref_chosen_logps,       # Log prob of "Winner" response (Refernece)
    ref_rejected_logps,     # Log prob of "Loser" response (Reference)
    beta=0.1
):
    """
    L_DPO = - log sigma ( beta * (log(pi_chosen/ref_chosen) - log(pi_rejected/ref_rejected)) )
    """
    # 1. Calculate log ratios (Implicit Reward difference)
    # log(pi/ref)
    chosen_logratios = policy_chosen_logps - ref_chosen_logps
    rejected_logratios = policy_rejected_logps - ref_rejected_logps

    # 2. Difference of log ratios (Reward_chosen - Reward_rejected)
    logits = chosen_logratios - rejected_logratios

    # 3. Applying Beta scale
    weighted_logits = beta * logits

    # 4. Loss: -log(sigmoid(logits))
    # This maximizes the margin between chosen and rejected
    loss = -F.logsigmoid(weighted_logits).mean()

    # Metrics for tracking
    chosen_rewards = beta * chosen_logratios.detach()
    rejected_rewards = beta * rejected_logratios.detach()

    return loss, chosen_rewards, rejected_rewards
```

---

## 5. Engineering Insights

### Why is DPO simpler?

- **No Value Function**: PPO needs a Critic (Value Network) to estimate future rewards. DPO removes this completely.
- **No Sampling**: PPO requires generating text (rollout) during training, which is slow. DPO uses pre-collected (Winner, Loser) pairs and just computes forward passes (like standard supervised learning).

### Memory Usage

- DPO requires loading **2 Models** simultaneously: the **Policy Model** (being trained) and the **Reference Model** (frozen).
- For a 70B model, this is heavy. Techniques like LoRA are often applied to the Policy, and the Reference model is quantized or offloaded.
