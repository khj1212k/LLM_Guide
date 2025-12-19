[< 상위 폴더로 이동](README.md)

# ReAct (Reason + Act)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**ReAct**는 LLM이 "생각(Reasoning)"과 "행동(Acting)"을 인터리브(Interleave)하며 복잡한 문제를 해결하도록 하는 프롬프팅 프레임워크입니다. 단순히 답변을 생성하는 것에서 나아가, **도구(Tool)를 호출**하고 **결과를 반성(Reflect)**합니다.

### 역사 (History)

- **논문**: "ReAct: Synergizing Reasoning and Acting in Language Models" (Yao et al., 2022).
- **영향**: LangChain, LlamaIndex 등 현대 에이전트 프레임워크의 핵심 설계 원칙이 됨.

---

## 2. 작동 원리 (Operating Principle)

### 사이클

1.  **Thought (생각)**: 현재 상태를 파악하고, 다음에 무엇을 해야 할지 추론합니다.
    - "사용자가 서울 날씨를 물었다. 현재 날씨 정보가 없다. 날씨 API를 호출해야겠다."
2.  **Action (행동)**: 도구(Tool)를 호출합니다.
    - `get_weather(city="Seoul")`
3.  **Observation (관찰)**: 도구의 결과를 받습니다.
    - "서울은 현재 맑음, 기온 25도입니다."
4.  **(반복)**: Observation을 바탕으로 다시 Thought. 목표 달성 시까지 반복.
5.  **Final Answer**: 충분한 정보를 얻으면 최종 답변 생성.

---

## 3. 시각적 다이어그램

```mermaid
graph TD
    Start[User Query] --> Thought1["Thought: Need to find weather"]
    Thought1 --> Action1["Action: get_weather(Seoul)"]
    Action1 --> Observation1["Observation: 25°C, Sunny"]
    Observation1 --> Thought2["Thought: I have the info. Respond."]
    Thought2 --> FinalAnswer["Final Answer: 서울은 현재 25도로 맑습니다."]
```
