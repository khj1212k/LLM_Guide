[< 상위 폴더로 이동](README.md)

# DPO (Direct Preference Optimization)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**DPO**는 복잡한 강화학습(RL) 과정 없이, 선호 데이터(Preference Data)를 사용하여 **직접(Direct)** 언어 모델을 최적화하는 기법입니다. "RLHF의 복잡함을 걷어내고, 단순한 분류 문제(Classification)로 풀자"는 아이디어입니다.

### 역사 (History)

- **논문**: "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (Rafailov et al., NeurIPS 2023).
- **영향**: 2023년 말부터 오픈소스 모델(Mistral, Zephyr 등)의 표준 정렬 방법론으로 자리 잡았습니다.

### 주요 특징 (Key Characteristics)

- **No Reward Model**: 별도의 보상 모델을 학습할 필요가 없습니다.
- **No PPO**: 불안정한 강화학습 루프가 없습니다.
- **수학적 동치**: RLHF가 최적화하려는 목적 함수와 수학적으로 동일한 해를 찾음이 증명되었습니다.

---

## 2. 작동 원리 (Operating Principle)

선호 데이터 쌍 $(x, y_w, y_l)$이 있을 때:

- $x$: 프롬프트.
- $y_w$: 승리(Winner) 답변.
- $y_l$: 패배(Loser) 답변.

DPO는 모델이 **패배 답변보다 승리 답변에 더 높은 확률**을 부여하도록 학습합니다.

$$ L*{DPO} = - \mathbb{E} \left[ \log \sigma \left( \beta \log \frac{\pi(y_w|x)}{\pi*{ref}(y*w|x)} - \beta \log \frac{\pi(y_l|x)}{\pi*{ref}(y_l|x)} \right) \right] $$

---

## 3. RLHF vs DPO 비교

| 특징        | RLHF (PPO)                       | DPO                   |
| :---------- | :------------------------------- | :-------------------- |
| **모델 수** | 4개 (Policy, Ref, Reward, Value) | 2개 (Policy, Ref)     |
| **안정성**  | 낮음 (하이퍼파라미터 민감)       | 높음 (지도 학습 수준) |
| **메모리**  | 매우 많이 필요                   | 상대적으로 적음       |
| **성능**    | 최상위권 (GPT-4)                 | 최상위권에 준함       |

```mermaid
graph TD
    Data[Preference Data (Win/Lose)] --> DPO_Loss
    Model[LLM Policy] --> DPO_Loss
    Ref[Reference LLM] --> DPO_Loss

    DPO_Loss[Compute DPO Gradient] --> Update[Update Weights]
```
