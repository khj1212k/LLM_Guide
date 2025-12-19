[< 상위 폴더로 이동](README.md)

# 창발적 능력 (Few-Shot & Chain-of-Thought)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**창발성(Emergence)**은 모델의 크기가 특정 임계점(약 10B~100B 파라미터)을 넘어서면, 작은 모델에서는 전혀 관찰되지 않던 능력들이 갑자기 나타나는 현상을 말합니다.

### 주요 능력 (Key Abilities)

1.  **Few-Shot Learning**: 소수의 예제만으로 새로운 태스크 적응.
2.  **Chain-of-Thought (CoT)**: "단계별로 생각해보자(Let's think step by step)"라는 프롬프트만으로 복잡한 추론 문제를 푸는 능력.
3.  **Instruction Following**: 지시문을 이해하고 따르는 능력 (추후 Instruction Tuning으로 강화됨).

---

## 2. 작동 원리 (Operating Principle)

### Chain-of-Thought (CoT)

모델에게 문제 해결의 **'중간 과정'**을 생성하도록 유도합니다.

- **Standard Prompt**:

  - Q: 철수는 사과 5개를 가지고 있다. 2개를 먹었다. 몇 개 남았나?
  - A: 3개. (단답형) -> 복잡한 문제에서 자주 틀림.

- **CoT Prompt**:
  - Q: 철수는 사과 5개를 가지고 있다. 2개를 먹었다. 몇 개 남았나?
  - A: **철수는 처음에 사과 5개를 가지고 있었습니다. 2개를 먹었으므로, 5 - 2 = 3입니다. 따라서 정답은 3개입니다.** (추론 과정 생성) -> 정답률 비약적 상승.

### 시각적 다이어그램

```mermaid
graph TD
    Input[Complex Logic Question] --> Standard[Standard Prompting]
    Standard --> Wrong[Wrong Answer]

    Input --> CoT[CoT Prompting\n(Let's think step by step)]
    CoT --> Step1[Reasoning Step 1]
    Step1 --> Step2[Reasoning Step 2]
    Step2 --> Correct[Correct Answer]
```
