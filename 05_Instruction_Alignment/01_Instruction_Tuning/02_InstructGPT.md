[< 상위 폴더로 이동](README.md)

# InstructGPT

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**InstructGPT**는 OpenAI가 GPT-3를 인간의 의도(Intention)에 맞게 정렬(Align)시킨 모델입니다. "유용하고(Helpful), 정직하며(Honest), 무해한(Harmless)" AI를 만드는 것을 목표로 합니다.

### 역사 (History)

- **논문**: "Training language models to follow instructions with human feedback" (Ouyang et al., NeurIPS 2022).
- **의의**: 단순히 텍스트를 예측하는 것이 아니라, 사용자가 진정으로 원하는 것에 답하게 하는 **RLHF(인간 피드백 기반 강화학습)** 파이프라인의 표준을 제시했습니다.

---

## 2. 3단계 학습 파이프라인 (The 3-Step Pipeline)

### Step 1: SFT (Supervised Fine-Tuning)

- **데이터**: 사람이 직접 작성한 질문(Prompt)과 이상적인 답변(Demonstration) 데이터셋 (약 13k 개).
- **학습**: GPT-3를 지도 학습(Supervised Learning)으로 미세 조정.
- **결과**: `SFT Model` (아직은 사람이 일일이 가르쳐야 함. 확장성 부족).

### Step 2: Reward Modeling (RM)

- **데이터**: 모델이 생성한 여러 답변(A, B, C, D)에 대해 라벨러가 선호도 순위를 매김 (Ranking). $A > C > B > D$. (약 33k 개 프롬프트).
- **학습**: 입력(프롬프트+답변)을 받으면 스칼라 점수(Scalar Reward)를 뱉는 보상 모델 학습.
- **수식**:
  $$ loss(\theta) = - \mathbb{E}_{(x, y_w, y_l) \sim D} [\log(\sigma(r_\theta(x, y*w) - r*\theta(x, y_l)))] $$
    (승리한 답변 $y_w$의 점수가 패배한 답변 $y_l$보다 높도록 학습)

### Step 3: PPO (Proximal Policy Optimization)

- **데이터**: 새로운 프롬프트 (라벨 없음) + RM의 피드백. (약 31k 개).
- **학습**: RM이 높은 점수를 주는 방향으로 정책 모델(SFT Model)을 강화학습.
- **결과**: `InstructGPT (RLHF Model)`.

---

## 3. 시각적 다이어그램

```mermaid
graph TD
    subgraph Step1_SFT
    Human[Human Demonstrations] --> SFT[Train SFT Model]
    end

    subgraph Step2_RM
    SFT_Out[Multiple Outputs] --> Rank[Human Ranking A>B>C]
    Rank --> TrainRM[Train Reward Model]
    end

    subgraph Step3_RL
    Step3_Prompt[New Prompts] --> Policy[Policy Model]
    Policy --> Output
    Output --> RM_Score[Reward Model Score]
    RM_Score --> PPO[PPO Update]
    end

    SFT --> Policy
    TrainRM --> RM_Score
```
