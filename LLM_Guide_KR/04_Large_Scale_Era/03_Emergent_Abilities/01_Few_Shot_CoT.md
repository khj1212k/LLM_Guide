[< 상위 폴더로 이동](README.md)

# 창발적 능력 (소수 샷 & 생각의 사슬)

## 1. 상세 설명

### 정의

**창발 (Emergence)**은 양적인 변화(규모)가 질적인 변화(새로운 능력)로 이어지는 현상입니다.
**생각의 사슬 (Chain-of-Thought, CoT)**은 모델이 최종 답변을 내리기 전에 중간 추론 단계를 생성하도록 유도하는 프롬프팅 기법으로, 복잡한 태스크의 성능을 획기적으로 향상시킵니다.

---

## 2. 고급 프롬프팅 기법

### A. 생각의 사슬 (Chain-of-Thought, CoT)

- **제로 샷 CoT**: 프롬프트 뒤에 단순히 *"Let's think step by step"*을 추가합니다.
- **매뉴얼 CoT**: 추론 단계가 포함된 소수 샷(few-shot) 예시를 제공합니다.

> **Q**: 로저에게 테니스 공 5개가 있습니다. 그는 테니스 공 2캔을 더 샀습니다. 각 캔에는 테니스 공 3개가 들어 있습니다. 그에게는 이제 몇 개의 테니스 공이 있습니까?
>
> **표준 A**: 11.
>
> **CoT A**: 로저는 공 5개로 시작했습니다. 3개들이 2캔은 $2 \times 3 = 6$개의 공을 의미합니다. $5 + 6 = 11$. 정답은 11입니다.

### B. 자기 일관성 (Self-Consistency, 다수결 투표)

단일 CoT 경로를 생성하면 환각(Hallucination) 오류가 발생할 수 있습니다.

1.  0이 아닌 온도를 사용하여 $k$개의 서로 다른 추론 경로를 샘플링합니다 (예: $k=40$).
2.  최종 답변에 대해 **다수결 투표 (Majority Vote)**를 수행합니다.
3.  **결과**: 추론 오류를 획기적으로 줄입니다.

### C. 생각의 나무 (Tree of Thoughts, ToT)

CoT를 트리 탐색(BFS/DFS)으로 일반화합니다. 모델은 여러 "생각"(노드)을 생성하고, 평가하고, 필요하면 역추적(Backtrack)합니다.

---

## 3. 시각화 다이어그램

```mermaid
graph TD
    subgraph "Prompting Strategies"
        direction TB

        %% Standard
        subgraph "Standard Prompting"
            Q1["Q: Roger has 5 balls.<br>Buys 2 cans of 3.<br>Total?"]
            A1["A: 11"]
            Q1 --> A1
        end

        %% CoT
        subgraph "Chain-of-Thought (CoT)"
            Q2["Q: Roger has 5 balls.<br>Buys 2 cans of 3.<br>Total?"]
            Reasoning["🧠 Thought:<br>1. Start with 5.<br>2. 2 cans * 3 = 6.<br>3. 5 + 6 = 11."]
            A2["A: 11"]

            Q2 --> Reasoning
            Reasoning --> A2
        end
    end

    %% Styling
    style Reasoning fill:#fff9c4,stroke:#fbc02d,stroke-dasharray: 5 5
```

---

## 4. 구현 로직 (Python)

**자기 일관성 (Self-Consistency)** 의사코드.

```python
def self_consistency_cot(question, model, k=10):
    answers = []
    # 다양성을 위해 높은 온도(예: 0.7)로 k번 샘플링
    for _ in range(k):
        prompt = f"Question: {question}\nLet's think step by step:\n"
        response = model.generate(prompt, temperature=0.7)
        final_ans = extract_answer(response) # 파싱 로직
        answers.append(final_ans)

    # 다수결 투표
    from collections import Counter
    most_common = Counter(answers).most_common(1)[0][0]
    return most_common

# 생각의 나무 (ToT) 개념
# 1. 문제를 단계별로 분해.
# 2. 다음 단계를 위한 후보 생성.
# 3. 후보 평가 (이게 유망한가?).
# 4. 탐색 (BFS 또는 DFS).
```

---

## 5. Engineering Insights

### CoT는 언제 도움이 되는가?

- **모델 크기 임계값**: CoT는 $>10B \sim 100B$ 파라미터 이상의 모델에서만 도움이 됩니다. 작은 모델의 경우 오히려 성능을 저하시킬 수 있습니다 (추론 과정을 환각함).
- **태스크 유형**: 수학, 논리, 상징적 추론에 필수적입니다. 단순 검색/조회 태스크에는 노이즈를 추가할 뿐입니다.

### 프롬프트 민감성

- **"심호흡 하세요 (Take a deep breath)"**: "내 경력에 아주 중요한 일이다" 또는 "심호흡 하세요"와 같은 감정적 프롬프트를 추가하는 것이 추론 벤치마크(예: GSM8K) 점수를 통계적으로 향상시킨다는 것이 밝혀졌습니다.
