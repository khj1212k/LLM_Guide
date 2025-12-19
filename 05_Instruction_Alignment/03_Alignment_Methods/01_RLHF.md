[< 상위 폴더로 이동](README.md)

# RLHF (Reinforcement Learning from Human Feedback)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**RLHF**는 인간의 피드백을 수치화된 보상(Reward)으로 변환하고, 이를 사용하여 언어 모델을 강화학습(RL)으로 최적화하는 방법론입니다.

### 핵심 아이디어

- **미분 불가능한 피드백 해결**: "이 글이 재밌다/재미없다"는 평가는 미분 불가능하여 역전파(Backpropagation)를 쓸 수 없습니다. 이를 강화학습으로 풉니다.
- **KL Divergence Penalty**: 모델이 보상 점수만 따내려고(Reward Hacking) 횡설수설하거나 편법을 쓰는 것을 막기 위해, 원래 언어 모델(SFT Model)의 분포에서 너무 멀어지지 않도록 제약을 겁니다.

---

## 2. PPO 목적 함수 (Objective Function)

가장 널리 쓰이는 PPO 알고리즘의 목적 함수는 다음과 같습니다.

$$ \text{maximize } \mathbb{E}_{(x, y) \sim \pi_{\phi}^{RL}} [r_\theta(x, y) - \beta \log \frac{\pi_{\phi}^{RL}(y|x)}{\pi^{SFT}(y|x)}] $$

1.  **$r_\theta(x, y)$ (보상)**: 보상 모델이 주는 점수. 높을수록 좋습니다.
2.  **$\beta \log (\pi^{RL} / \pi^{SFT})$ (KL 페널티)**:
    - 현재 학습 중인 모델($\pi^{RL}$)과 초기 모델($\pi^{SFT}$)의 확률 분포 차이(KL Divergence)를 계산합니다.
    - 이 차이가 클수록 페널티(음수)를 받아, 모델이 기존 지식을 파괴하지 않도록 붙잡아 둡니다.
    - $\beta$: 페널티의 강도를 조절하는 하이퍼파라미터.

---

## 3. 학습 과정 (Flow)

1.  **Rollout**: 프롬프트 $x$를 입력받아 답변 $y$를 생성.
2.  **Evaluate**: 답변 $y$를 Reward Model에 넣어 점수 $R$ 획득.
3.  **Compute Advantage**: GAE(Generalized Advantage Estimation) 등으로 이득(Advantage) 계산.
4.  **Update**: 정책 모델 업데이트 (Clipping 적용하여 급격한 변화 방지).

```mermaid
graph LR
    Env[Environment\n(Prompts)] --> Policy
    Policy -- Action (Text) --> RM[Reward Model]
    RM -- Reward --> Algorithm[PPO / TRPO]
    Algorithm -- Policy Update --> Policy

    Comparison[KL Divergence] -- Penalty --> Algorithm
    InitModel[Initial SFT Model] --> Comparison
```
