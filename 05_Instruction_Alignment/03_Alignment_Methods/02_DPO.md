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

```mermaid
graph TD
    subgraph "RLHF (Complex)"
    D1[Data] --> RM[Reward Model]
    RM --> PPO[PPO Loop]
    PPO --> Result1[Aligned Model]
    end

    subgraph "DPO (Simple)"
    D2[Preference Data] --> Loss[DPO Loss]
    Loss --> Result2[Aligned Model]
    end

    style DPO fill:#e1f5fe,stroke:#01579b
```
