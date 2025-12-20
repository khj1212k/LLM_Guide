[< Go to Parent](README.md)

# LoRA (Low-Rank Adaptation)

## 1. Detailed Description

### Definition

**LoRA** is a PEFT (Parameter-Efficient Fine-Tuning) technique that freezes the pre-trained model weights and injects trainable rank decomposition matrices.

### Intrinsic Dimension Hypothesis

The hypothesis that the change in weights ($\Delta W$) during fine-tuning has a low "intrinsic rank". We don't need to update the full high-dimensional matrix.

---

## 2. Operating Principle

### Low-Rank Decomposition

For a pre-trained weight matrix $W_0 \in \mathbb{R}^{d \times k}$, the update is constrained as:
$$ W = W_0 + \Delta W = W_0 + BA $$
where $B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times k}$ and rank $r \ll \min(d, k)$.

- **Forward Pass**:
  $$ h = W_0 x + BA x $$
- **Initialization**: $A$ is random Gaussian, $B$ is zero. So $\Delta W = 0$ at the start.
- **Scaling**: $\Delta W x = \frac{\alpha}{r} BA x$. Tuning $\alpha$ (alpha) behaves like tuning the learning rate.

---

## 3. Benefits

| Aspect               | Full Fine-Tuning                        | LoRA (r=16)                          |
| :------------------- | :-------------------------------------- | :----------------------------------- |
| **Trainable Params** | 100%                                    | **< 0.1%**                           |
| **Memory (VRAM)**    | High (Optimizer states for all weights) | **Low** (Only for A, B)              |
| **Storage**          | Checkpoint = Model Size (GBs)           | Checkpoint = Adapters (MBs)          |
| **Inference**        | No overhead (if merged)                 | No overhead (Compute $W = W_0 + BA$) |

![Mermaid Diagram](../../../assets/images/mermaid_f6a08c47.png)

---

## 4. Implementation Code (PyTorch)

A **LoRA Linear Layer** implementation.

```python
import torch
import torch.nn as nn
import math

class LoRALayer(nn.Module):
    def __init__(self, in_features, out_features, rank=16, alpha=32):
        super().__init__()
        # 1. Standard Linear Layer (Frozen)
        self.linear = nn.Linear(in_features, out_features)
        self.linear.weight.requires_grad = False

        # 2. LoRA Matrices (Trainable)
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        self.scale = alpha / rank
        self.reset_parameters()

    def reset_parameters(self):
        # Initialize A with Gaussian, B with Zeros
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        # h = Wx + (BA)x * scale
        original_output = self.linear(x)
        lora_output = (x @ self.lora_A.T @ self.lora_B.T) * self.scale
        return original_output + lora_output
```

---

## 5. Engineering Insights

### Rank ($r$) vs Alpha ($\alpha$)

- **Rank**: Determines the capacity of the adapter. $r=8$ or $r=16$ is standard for 7B models.
- **Alpha**: Scaling factor.
  - If `alpha` is high, LoRA updates have a stronger effect relative to the base model.
  - **Rule of Thumb**: Set `alpha = 2 * r` (e.g., $r=16, \alpha=32$).

### Merging Weights

- For deployment, we **merge** LoRA weights back into the base model to remove inference latency.
- $W_{merged} = W_0 + \frac{\alpha}{r} BA$.
- This restores the model architecture to its original state, so no special code is needed for inference.
