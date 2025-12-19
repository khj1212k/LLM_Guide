[< 상위 폴더로 이동](README.md)

# InstructGPT

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**InstructGPT**는 OpenAI가 GPT-3를 인간의 의도(Intention)에 맞게 정렬(Align)시킨 모델입니다. **ChatGPT의 직계 조상**이라고 할 수 있습니다.

### 역사 (History)

- **논문**: "Training language models to follow instructions with human feedback" (Ouyang et al., NeurIPS 2022).
- **문제 인식**: GPT-3는 말을 잘하지만, 거짓말을 하거나 편향된 내용을 생성하고, 사용자의 지시를 무시하는 경향이 있었습니다 (Misalignment).

### 주요 특징 (Key Characteristics)

- **작아도 더 낫다**: 1.3B 크기의 InstructGPT가 175B 크기의 GPT-3보다 사람이 선호하는 답변을 생성했습니다.
- **3단계 학습**: SFT $\to$ RM $\to$ PPO 라는 현대 LLM 학습의 표준 파이프라인 정립.

---

## 2. 3단계 학습 파이프라인 (Pipeline)

1.  **SFT (Supervised Fine-Tuning)**: 사람이 직접 작성한 모범 답안으로 GPT-3를 튜닝합니다. (정책 모델 초기화).
2.  **RM (Reward Model)**: 모델이 생성한 여러 답변(A, B, C, D)에 대해 사람이 순위를 매깁니다(Ranking). 이 순위를 예측하는 보상 모델을 학습합니다.
3.  **PPO (Reinforcement Learning)**: RM이 주는 점수를 최대화하도록, 강화학습(PPO)을 통해 정책 모델을 최적화합니다.

---

## 3. 시각적 다이어그램

```mermaid
graph LR
    Step1[Step 1: SFT] -- "Human Demonstrations" --> Policy[SFT Policy]
    Step2[Step 2: Reward Model] -- "Rankings (A > B)" --> RM[Reward Model]
    Step3[Step 3: PPO] -- "Optimize against RM" --> InstructGPT

    Policy --> Step3
    RM --> Step3
```
