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

```mermaid
graph TD
    Input[Input x]

    subgraph "Forward Pass"
    Frozen[Pre-trained W_0 (Frozen)]
    Adapter[Adapter BA (Trainable)]

    Input --> Frozen --> Out1
    Input --> Adapter --> Out2
    end

    Out1 --> Add((+))
    Out2 --> Add
    Add --> Output[h]
```
