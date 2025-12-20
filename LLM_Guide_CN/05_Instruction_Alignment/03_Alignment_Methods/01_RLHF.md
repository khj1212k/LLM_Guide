[< 返回上级](README.md)

# RLHF (基于人类反馈的强化学习)

## 1. 详细描述

### 定义

**RLHF** 是一种使用强化学习来优化语言模型的方法，其奖励源自人类偏好。

### 关键思想

- **不可微反馈**: 人类判断（“这看起来不错”）不能直接反向传播。我们训练一个 **奖励模型 (Reward Model)** 来近似这种判断。
- **对齐税 (Alignment Tax)**: 针对人类偏好进行优化可能会略微降低标准 NLP 基准测试的性能（例如，校准度）。

---

## 2. PPO 目标函数

目标函数在最大化奖励的同时，惩罚与参考 (SFT) 模型及的偏差：

$$ \text{maximize } \mathbb{E}_{(x, y) \sim \pi_{\phi}^{RL}} [r_\theta(x, y) - \beta \log \frac{\pi_{\phi}^{RL}(y|x)}{\pi^{SFT}(y|x)}] $$

1.  **$r_\theta(x, y)$ (奖励)**: 来自奖励模型的分数。
2.  **KL 惩罚项**: $\log (\pi^{RL} / \pi^{SFT})$。
    - 衡量当前策略和初始 SFT 策略之间的 **KL 散度**。
    - 防止 **奖励黑客 (Reward Hacking)**（生成欺骗奖励模型的无意义文本）。
    - $\beta$: 控制此约束的强度。

---

## 3. 训练流程

1.  **Rollout**: 从提示 $x$ 生成响应 $y$。
2.  **Evaluate**: 从奖励模型获得奖励 $R$。
3.  **Advantage**: 计算广义优势估计 (GAE)。
4.  **Update**: 使用 PPO 更新权重（带裁剪）。

![Mermaid Diagram](../../../assets/images/mermaid_4cbbe3ff.png)

---

## 4. 代码实现 (PyTorch)

**PPO 损失计算** 的逻辑 (简化版)。

```python
import torch
import torch.nn.functional as F

def ppo_loss(
    logprobs,         # 选中动作的 Log prob (当前策略)
    old_logprobs,     # 选中动作的 Log prob (Rollout 时的旧策略)
    advantages,       # GAE 优势 (通过奖励模型计算)
    clip_param=0.2    # 裁剪的 Epsilon (例如 0.2)
):
    # 1. 计算比率 (pi_theta / pi_old)
    # ratios = exp(log_current - log_old)
    ratios = torch.exp(logprobs - old_logprobs)

    # 2. 代理目标 1: 未裁剪
    surr1 = ratios * advantages

    # 3. 代理目标 2: 裁剪
    # 将比率限制在 0.8 和 1.2 之间
    surr2 = torch.clamp(ratios, 1.0 - clip_param, 1.0 + clip_param) * advantages

    # 4. 最终损失: 最大化下界 (最小化负值)
    # 取两个代理的最小值 (悲观更新)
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

### PPO 的不稳定性

- **超参数敏感性**: $\beta$ (KL 惩罚) 至关重要。
  - 如果 $\beta$ 太低 $\to$ **奖励黑客** (模式崩溃，输出乱码)。
  - 如果 $\beta$ 太高 $\to$ **不学习** (坚持 SFT 模型)。
- **奖励模型过度优化**: RM 是一个代理。针对它过度优化会导致“古德哈特定律”(当一个指标成为目标时，它就不再是一个好的指标)。

### 为什么要用 KL 散度？

- 我们信任 SFT 模型的语言能力（语法、连贯性）。
- 我们希望将分布向高奖励方向*轻微*移动，而不破坏语言结构。
