[< 상위 폴더로 이동](README.md)

# RLHF (인간 피드백 기반 강화 학습)

## 1. 상세 설명

### 정의

**RLHF (Reinforcement Learning from Human Feedback)**는 인간의 선호도에서 파생된 보상을 사용하여 강화 학습으로 언어 모델을 최적화하는 방법론입니다.

### 핵심 아이디어

- **미분 불가능한 피드백**: 인간의 판단("이거 괜찮네")은 직접 역전파할 수 없습니다. 우리는 이 판단을 근사하기 위해 **보상 모델 (Reward Model)**을 학습시킵니다.
- **정렬 세금 (Alignment Tax)**: 인간의 선호도에 맞춰 최적화하면 표준 NLP 벤치마크 성능(예: 보정, calibration)이 약간 저하될 수 있습니다.

---

## 2. PPO 목적 함수

목적 함수는 보상을 최대화하면서 참조(SFT) 모델로부터의 편차를 페널티로 부과합니다:

$$ \text{maximize } \mathbb{E}_{(x, y) \sim \pi_{\phi}^{RL}} [r_\theta(x, y) - \beta \log \frac{\pi_{\phi}^{RL}(y|x)}{\pi^{SFT}(y|x)}] $$

1.  **$r_\theta(x, y)$ (보상)**: 보상 모델에서 얻은 점수.
2.  **KL 페널티 항**: $\log (\pi^{RL} / \pi^{SFT})$.
    - 현재 정책과 초기 SFT 정책 간의 **KL 발산 (KL Divergence)**을 측정합니다.
    - **보상 해킹 (Reward Hacking)**(보상 모델을 속이는 무의미한 텍스트 생성)을 방지합니다.
    - $\beta$: 이 제약 조건의 강도를 제어합니다.

---

## 3. 학습 흐름

1.  **롤아웃 (Rollout)**: 프롬프트 $x$에서 응답 $y$를 생성합니다.
2.  **평가 (Evaluate)**: 보상 모델로부터 보상 $R$을 받습니다.
3.  **어드밴티지 (Advantage)**: 일반화된 어드밴티지 추정(GAE)을 계산합니다.
4.  **업데이트 (Update)**: PPO를 사용하여 가중치를 업데이트합니다 (클리핑 포함).

```mermaid
graph TD
    subgraph "RLHF: Alignment Loop"
        direction TB

        %% Step 1
        subgraph "Step 1: Rollout"
            Prompt["📝 Prompt"]
            Policy["🤖 Policy Model (actor)"]
            Response["💬 Generated Text"]

            Prompt --> Policy
            Policy --> Response
        end

        %% Step 2
        subgraph "Step 2: Evaluation"
            RM["⚖️ Reward Model (critic)"]
            Score["💎 Reward Score"]

            Response --> RM
            RM --> Score
        end

        %% Step 3
        subgraph "Step 3: Optimization (PPO)"
            Algo["📉 PPO Algorithm"]
            Update["🔄 Update Weights"]

            Score --> Algo
            Algo --> Update
            Update -.-> |"New Policy"| Policy
        end

        %% KL Penalty
        RefModel["🗿 Reference Model<br>(Frozen SFT)"]
        KL["KL Penalty"]

        Prompt --> RefModel
        RefModel --> KL
        Policy --> KL
        KL --> Algo
    end

    %% Styling
    style RM fill:#fff9c4,stroke:#fbc02d
    style Algo fill:#e1bee7,stroke:#8e24aa
    style Score fill:#e8f5e9,stroke:#2e7d32
```

---

## 4. 구현 코드 (PyTorch)

**PPO 손실 계산** 로직 (단순화).

```python
import torch
import torch.nn.functional as F

def ppo_loss(
    logprobs,         # 선택된 행동의 로그 확률 (현재 정책)
    old_logprobs,     # 선택된 행동의 로그 확률 (롤아웃 당시의 이전 정책)
    advantages,       # GAE 어드밴티지 (보상 모델을 통해 계산됨)
    clip_param=0.2    # 클리핑을 위한 엡실론 (예: 0.2)
):
    # 1. 비율 계산 (pi_theta / pi_old)
    # ratios = exp(log_current - log_old)
    ratios = torch.exp(logprobs - old_logprobs)

    # 2. 대리 목적 함수 1: 클리핑 없음
    surr1 = ratios * advantages

    # 3. 대리 목적 함수 2: 클리핑
    # 비율을 0.8과 1.2 사이로 제한
    surr2 = torch.clamp(ratios, 1.0 - clip_param, 1.0 + clip_param) * advantages

    # 4. 최종 손실: 하한 최대화 (음수 최소화)
    # 두 대리 함수 중 작은 값을 취함 (비관적 업데이트)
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

### PPO의 불안정성

- **하이퍼파라미터 민감도**: $\beta$ (KL 페널티)가 매우 중요합니다.
  - $\beta$가 너무 낮으면 $\to$ **보상 해킹** (모드 붕괴, 횡설수설 출력).
  - $\beta$가 너무 높으면 $\to$ **학습 안 됨** (SFT 모델에 고착).
- **보상 모델 과최적화**: RM은 대리자일 뿐입니다. 이를 너무 과하게 최적화하면 "굿하트의 법칙(Goodhart's Law)" (측정 지표가 목표가 되면 더 이상 좋은 측정 지표가 아니다)이 발생합니다.

### 왜 KL 발산을 사용하는가?

- 우리는 SFT 모델의 언어 능력(문법, 일관성)을 신뢰합니다.
- 우리는 언어 구조를 깨뜨리지 않으면서 분포를 높은 보상 쪽으로 _약간만_ 이동시키기를 원합니다.
