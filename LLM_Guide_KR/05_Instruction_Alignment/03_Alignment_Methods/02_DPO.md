[< 상위 폴더로 이동](README.md)

# DPO (직접 선호도 최적화)

## 1. 상세 설명

### 정의

**DPO (Direct Preference Optimization)**는 별도의 보상 모델이나 PPO 루프 **없이** 선호도 데이터에 대해 직접 정책을 최적화하는 효율적인 정렬 기법입니다.

### 역사

- **논문**: "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (Rafailov et al., NeurIPS 2023).
- **핵심 통찰**: RLHF 목적 함수의 최적 정책은 닫힌 형태(closed form)로 풀 수 있습니다. 보상 항을 오직 정책 확률만 사용하여 다시 쓸 수 있습니다.

---

## 2. 동작 원리

### A. 유도

최적 보상 $r(x, y)$는 최적 정책 $\pi^*$와 다음과 같은 관계가 있습니다:
$$ r(x, y) = \beta \log \frac{\pi^\*(y|x)}{\pi\_{ref}(y|x)} + Z(x) $$

### B. DPO 손실 함수

위 식을 Bradley-Terry 선호도 모델에 대입하면 DPO 손실을 얻습니다:

$$ L*{DPO}(\pi*\theta; \pi*{ref}) = - \mathbb{E}*{(x, y*w, y_l) \sim D} \left[ \log \sigma \left( \beta \log \frac{\pi*\theta(y*w|x)}{\pi*{ref}(y*w|x)} - \beta \log \frac{\pi*\theta(y*l|x)}{\pi*{ref}(y_l|x)} \right) \right] $$

- **해석**:
  - Ref 모델 대비 **승자 (Winner)** ($y_w$)의 가능성을 높입니다.
  - Ref 모델 대비 **패자 (Loser)** ($y_l$)의 가능성을 낮춥니다.
  - $\beta$ 항은 암묵적으로 KL 발산 제약 조건을 처리합니다.

---

## 3. RLHF vs DPO 비교

| 특징       | RLHF (PPO)                                  | DPO                              |
| :--------- | :------------------------------------------ | :------------------------------- |
| **복잡도** | **높음** (4개 모델: 정책, 참조, 보상, 가치) | **낮음** (2개 모델: 정책, 참조)  |
| **안정성** | 불안정 (하이퍼파라미터 민감)                | **안정적** (지도 학습처럼 수렴)  |
| **성능**   | 최신 기술 (SOTA) (GPT-4)                    | 오픈 모델에서 비슷하거나 더 좋음 |

```mermaid
graph TD
    subgraph "DPO: Direct Preference Optimization"
        direction TB

        %% Inputs
        subgraph "Preference Data"
            Prompt["📝 Prompt x"]
            Win["✅ Chosen y_w"]
            Lose["❌ Rejected y_l"]
        end

        %% Models
        subgraph "Forward Pass"
            Policy["🔥 Policy Model π_θ"]
            Ref["❄️ Reference Model π_ref"]

            Prompt --> Policy
            Prompt --> Ref
        end

        %% Log Probs
        subgraph "Likelihood Ratio"
            LogP_W["log π(y_w) / π_ref(y_w)"]
            LogP_L["log π(y_l) / π_ref(y_l)"]

            Policy --> LogP_W
            Ref --> LogP_W

            Policy --> LogP_L
            Ref --> LogP_L

            Win --> LogP_W
            Lose --> LogP_L
        end

        %% Loss
        subgraph "DPO Loss"
            Diff["Margin = LogP_W - LogP_L"]
            Sigmoid["Log Sigmoid"]
            Objective["Maximize Margin"]

            LogP_W --> Diff
            LogP_L --> Diff
            Diff --> Sigmoid --> Objective
        end

        Objective -.-> |"Gradient Update"| Policy
    end

    %% Styling
    style Win fill:#e8f5e9,stroke:#2e7d32
    style Lose fill:#ffccbc,stroke:#ff5722
    style Objective fill:#fff9c4,stroke:#fbc02d
```

---

## 4. 구현 코드 (PyTorch)

정확한 **DPO 손실** 함수.

```python
import torch
import torch.nn.functional as F

def dpo_loss(
    policy_chosen_logps,    # "승자" 응답의 로그 확률 (정책)
    policy_rejected_logps,  # "패자" 응답의 로그 확률 (정책)
    ref_chosen_logps,       # "승자" 응답의 로그 확률 (참조)
    ref_rejected_logps,     # "패자" 응답의 로그 확률 (참조)
    beta=0.1
):
    """
    L_DPO = - log sigma ( beta * (log(pi_chosen/ref_chosen) - log(pi_rejected/ref_rejected)) )
    """
    # 1. 로그 비율 계산 (암시적 보상 차이)
    # log(pi/ref)
    chosen_logratios = policy_chosen_logps - ref_chosen_logps
    rejected_logratios = policy_rejected_logps - ref_rejected_logps

    # 2. 로그 비율의 차이 (Reward_chosen - Reward_rejected)
    logits = chosen_logratios - rejected_logratios

    # 3. Beta 스케일 적용
    weighted_logits = beta * logits

    # 4. 손실: -log(sigmoid(logits))
    # 이것은 승자와 패자 사이의 마진을 최대화합니다
    loss = -F.logsigmoid(weighted_logits).mean()

    # 추적을 위한 지표
    chosen_rewards = beta * chosen_logratios.detach()
    rejected_rewards = beta * rejected_logratios.detach()

    return loss, chosen_rewards, rejected_rewards
```

---

## 5. Engineering Insights

### 왜 DPO가 더 간단한가?

- **가치 함수 없음**: PPO는 미래의 보상을 추정하기 위해 비평가(Value Network)가 필요합니다. DPO는 이를 완전히 제거합니다.
- **샘플링 없음**: PPO는 학습 중에 텍스트 생성(롤아웃)을 해야 하는데, 이는 느립니다. DPO는 미리 수집된 (승자, 패자) 쌍을 사용하며 오직 순전파(forward pass)만 계산합니다 (표준 지도 학습처럼).

### 메모리 사용량

- DPO는 **2개의 모델**을 동시에 로드해야 합니다: **정책 모델** (학습 중) 및 **참조 모델** (동결).
- 70B 모델의 경우 이는 무겁습니다. 보통 정책에는 LoRA를 적용하고, 참조 모델은 양자화하거나 CPU로 오프로드하는 기법이 적용됩니다.
