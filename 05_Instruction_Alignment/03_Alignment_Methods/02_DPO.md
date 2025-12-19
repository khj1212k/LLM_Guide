[< 상위 폴더로 이동](README.md)

# DPO (Direct Preference Optimization)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**DPO**는 복잡한 강화학습(PPO)과 별도의 보상 모델(Reward Model) 학습 과정 없이, 선호 데이터(Preference Data)에 대해 **정책 모델 자체를 직접 최적화**하는 혁신적인 기법입니다.

### 역사 (History)

- **논문**: "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (Rafailov et al., NeurIPS 2023).
- **핵심 발견**: RLHF의 보상 최대화 문제는 닫힌 형태(Closed-form)의 수학적 해를 가지며, 이를 이용하면 RL 없이 지도 학습(Classification) 문제로 변환할 수 있다.

---

## 2. 작동 원리 (Operating Principle)

### A. 유도 과정 (Derivation)

RLHF의 최적 정책 $\pi^*$는 보상 함수 $r(x, y)$와 다음과 같은 관계가 있음이 증명되었습니다.
$$ r(x, y) = \beta \log \frac{\pi^\*(y|x)}{\pi\_{ref}(y|x)} + Z(x) $$
즉, 보상(Reward)은 "참조 모델 대비 최적 모델의 확률 비율(Log Ratio)"로 표현될 수 있습니다.

### B. 손실 함수 (Loss Function)

위 식을 Bradley-Terry 모델(선호도 확률)에 대입하면, DPO의 손실 함수가 나옵니다.

$$ L*{DPO}(\pi*\theta; \pi*{ref}) = - \mathbb{E}*{(x, y*w, y_l) \sim D} \left[ \log \sigma \left( \beta \log \frac{\pi*\theta(y*w|x)}{\pi*{ref}(y*w|x)} - \beta \log \frac{\pi*\theta(y*l|x)}{\pi*{ref}(y_l|x)} \right) \right] $$

- **직관적 해석**:
  - $\pi_\theta(y_w|x)$ (이긴 답변의 확률)은 높이고,
  - $\pi_\theta(y_l|x)$ (진 답변의 확률)은 낮춥니다.
  - 단, $\pi_{ref}$(원래 모델)와의 비율을 사용하므로 KL Divergence 제약이 자동으로 포함됩니다.

---

## 3. RLHF vs DPO 비교

| 특징       | RLHF (PPO)                                               | DPO                                           |
| :--------- | :------------------------------------------------------- | :-------------------------------------------- |
| **복잡도** | **높음** (Policy, Value, Reward, Ref 모델 4개 로드 필요) | **낮음** (Policy, Ref 모델 2개면 충분)        |
| **안정성** | 낮음 (발산하기 쉬움)                                     | **높음** (Loss가 수렴함)                      |
| **성능**   | 최고점 (GPT-4)                                           | RLHF와 대등하거나 약간 우수 (Zephyr, Mistral) |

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
