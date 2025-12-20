[< 返回上级](README.md)

# DPO (直接偏好优化)

## 1. 详细描述

### 定义

**DPO** 是一种高效的对齐技术，它直接在偏好数据上优化策略，而**无需**单独的奖励模型或 PPO 循环。

### 历史

- **论文**: "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (Rafailov et al., NeurIPS 2023).
- **核心洞察**: RLHF 目标的最优策略可以封闭形式求解。我们可以仅使用策略概率重写奖励项。

---

## 2. 工作原理

### A. 推导

最优奖励 $r(x, y)$ 与最优策略 $\pi^*$ 的关系为：
$$ r(x, y) = \beta \log \frac{\pi^\*(y|x)}{\pi\_{ref}(y|x)} + Z(x) $$

### B. DPO 损失函数

将上述代入 Bradley-Terry 偏好模型得出 DPO 损失：

$$ L*{DPO}(\pi*\theta; \pi*{ref}) = - \mathbb{E}*{(x, y*w, y_l) \sim D} \left[ \log \sigma \left( \beta \log \frac{\pi*\theta(y*w|x)}{\pi*{ref}(y*w|x)} - \beta \log \frac{\pi*\theta(y*l|x)}{\pi*{ref}(y_l|x)} \right) \right] $$

- **解释**:
  - 相对于 Ref 模型，增加 **赢家 (Winner)** ($y_w$) 的可能性。
  - 相对于 Ref 模型，减少 **输家 (Loser)** ($y_l$) 的可能性。
  - $\beta$ 项隐式处理 KL 散度约束。

---

## 3. RLHF vs DPO 对比

| 特征       | RLHF (PPO)                                | DPO                           |
| :--------- | :---------------------------------------- | :---------------------------- |
| **复杂度** | **高** (4 个模型: 策略, 参考, 奖励, 价值) | **低** (2 个模型: 策略, 参考) |
| **稳定性** | 不稳定 (对超参数敏感)                     | **稳定** (像监督学习一样收敛) |
| **性能**   | 最先进 (GPT-4)                            | 在开源模型上相当 / 更好       |

![Mermaid Diagram](../../../assets/images/mermaid_f687e2c1.png)

---

## 4. 代码实现 (PyTorch)

确切的 **DPO 损失** 函数。

```python
import torch
import torch.nn.functional as F

def dpo_loss(
    policy_chosen_logps,    # "赢家"响应的 Log prob (策略)
    policy_rejected_logps,  # "输家"响应的 Log prob (策略)
    ref_chosen_logps,       # "赢家"响应的 Log prob (参考)
    ref_rejected_logps,     # "输家"响应的 Log prob (参考)
    beta=0.1
):
    """
    L_DPO = - log sigma ( beta * (log(pi_chosen/ref_chosen) - log(pi_rejected/ref_rejected)) )
    """
    # 1. 计算对数比率 (隐式奖励差异)
    # log(pi/ref)
    chosen_logratios = policy_chosen_logps - ref_chosen_logps
    rejected_logratios = policy_rejected_logps - ref_rejected_logps

    # 2. 对数比率之差 (Reward_chosen - Reward_rejected)
    logits = chosen_logratios - rejected_logratios

    # 3. 应用 Beta 缩放
    weighted_logits = beta * logits

    # 4. 损失: -log(sigmoid(logits))
    # 这最大化了赢家和输家之间的边际
    loss = -F.logsigmoid(weighted_logits).mean()

    # 用于跟踪的指标
    chosen_rewards = beta * chosen_logratios.detach()
    rejected_rewards = beta * rejected_logratios.detach()

    return loss, chosen_rewards, rejected_rewards
```

---

## 5. Engineering Insights

### 为什么 DPO 更简单？

- **没有价值函数**: PPO 需要一个批评者 (价值网络) 来估计未来的奖励。DPO 完全消除了这一点。
- **无需采样**: PPO 需要在训练期间生成文本 (rollout)，这很慢。DPO 使用预先收集的 (赢家, 输家) 对，仅计算前向传递（像标准监督学习一样）。

### 内存使用

- DPO 需要同时加载 **2 个模型**：**策略模型** (正在训练) 和 **参考模型** (冻结)。
- 对于 70B 模型，这很重。通常对策略应用 LoRA，并将参考模型量化或卸载到 CPU。
