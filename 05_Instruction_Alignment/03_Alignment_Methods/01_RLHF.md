[< 상위 폴더로 이동](README.md)

# RLHF (Reinforcement Learning from Human Feedback)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**RLHF**는 인간의 피드백을 보상 신호(Reward Signal)로 사용하여 언어 모델을 강화학습으로 최적화하는 기법입니다. "인간이 보기에 좋은 글"을 쓰도록 모델을 훈련시킵니다.

### 주요 특징 (Key Characteristics)

- **선호도(Preference) 기반**: 정답이 딱 정해져 있지 않은 문제(예: "재미있는 이야기 써줘")에서 인간의 선호도를 반영하기 좋습니다.
- **KL Divergence Penalty**: 모델이 너무 보상만 쫓느라(Reward Hacking) 원래 언어 능력을 잃어버리지 않도록, 초기 모델과의 차이(KL Divergence)에 벌점을 줍니다.

---

## 2. 핵심 알고리즘: PPO (Proximal Policy Optimization)

OpenAI가 주로 사용하는 강화학습 알고리즘입니다.

1.  **환경(Environment)**: 프롬프트.
2.  **행동(Action)**: 답변 생성.
3.  **보상(Reward)**: Reward Model이 예측한 점수.
4.  **업데이트**: 점수를 높이는 방향으로 가중치 업데이트. (단, 너무 급격하게 변하지 않도록 Clip을 씌움).

---

## 3. 장단점 (Pros & Cons)

- **장점**: 인간의 미묘한 뉘앙스나 윤리적 기준을 반영할 수 있습니다 (Safety).
- **단점**:
  - 학습 파이프라인이 매우 복잡하고 불안정합니다.
  - Reward Model 학습을 위한 라벨링 비용이 매우 비쌉니다.

```mermaid
graph TD
    Prompt --> LLM[LLM Agent]
    LLM --> Answer
    Answer --> RM[Reward Model]
    RM --> Score[Scalar Score]
    Score --> PPO[PPO Algorithm]
    PPO -- "Update Weights" --> LLM
```
