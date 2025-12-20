[< 상위 폴더로 이동](README.md)

# ReAct (추론 + 행동)

## 1. 상세 설명

### 정의

**ReAct**는 LLM이 **추론(Reasoning)**(생각)과 **행동(Acting)**(도구 사용)을 번갈아 수행하게 하는 프롬프팅 프레임워크입니다. 모델이 단순히 행동을 환각하거나 계획 없이 맹목적으로 행동하는 것을 방지합니다.

### 역사

- **논문**: "ReAct: Synergizing Reasoning and Acting in Language Models" (Yao et al., ICLR 2023).

---

## 2. 루프: 생각하고, 행동하고, 관찰하기

표준 LLM은 "통 속의 뇌"처럼 행동합니다. ReAct는 그들에게 손(도구)과 눈(관찰)을 줍니다.

- **생각 (Thought)**: 모델이 다음에 무엇을 할지 추론합니다. _"먼저 애플의 주가를 검색해야 해."_
- **행동 (Action)**: 모델이 명령을 내보냅니다. `Search["Apple stock price"]`
- **관찰 (Observation)**: 환경(파이썬 스크립트)이 명령을 실행하고 결과를 반환합니다. _"180.5 USD"_
- **생각 (Thought)**: _"이제 마이크로소프트와 비교해야 해."_ ...

### 프롬프트 템플릿 예시

> 당신은 에이전트입니다.
> 질문: 콜로라도 조산운동의 동쪽 부분이 뻗어 있는 지역의 해발 고도 범위는 어떻게 됩니까?
>
> 생각 1: 콜로라도 조산운동을 검색해야 해...
> 행동 1: Search[Colorado orogeny]
> 관찰 1: 동쪽 부분은 하이 플레인스로 뻗어 있다...
> 생각 2: 동쪽 부분은 하이 플레인스야. 하이 플레인스의 고도를 찾아야 해.
> 행동 2: Search[High Plains elevation]
> ...

---

## 3. 시각화 다이어그램

```mermaid
graph TD
    subgraph "ReAct: Reasoning + Acting"
        direction TB

        Question["❓ User Question"]

        %% Loop
        subgraph "Agent Loop"
            Thought["🧠 Thought<br>(Reasoning about what to do)"]
            Action["🛠️ Action<br>(Tool Call: Search/Calc)"]
            Env["🌍 Environment<br>(API/Tool Execution)"]
            Obs["👀 Observation<br>(Tool Output)"]

            Thought --> Action
            Action --> Env
            Env --> Obs
            Obs -.-> |"Next Step"| Thought
        end

        Answer["✅ Final Answer"]

        Question --> Thought
        Thought --> |"Sufficient Info"| Answer
    end

    %% Styling
    style Thought fill:#e1f5fe,stroke:#0277bd
    style Action fill:#fff9c4,stroke:#fbc02d
    style Obs fill:#e8f5e9,stroke:#2e7d32
```

---

## 4. 구현 코드 (Python)

**ReAct 에이전트**의 핵심 루프.

```python
def react_agent_loop(query, max_steps=5):
    prompt = f"Question: {query}\n"

    for step in range(max_steps):
        # 1. 생각 & 행동 생성
        # 프롬프트에 "Thought:"를 추가하여 추론 유도
        prompt += f"Thought {step+1}:"
        response = llm.generate(prompt, stop=["Observation:"])
        # 응답 예: " I need to search... \nAction 1: Search[...]"

        prompt += response

        # 2. 행동 파싱
        action_name, action_arg = parse_action(response)

        if action_name == "Finish":
            return action_arg

        # 3. 실행 (관찰)
        result = execute_tool(action_name, action_arg)

        # 4. 관찰 추가
        prompt += f"\nObservation {step+1}: {result}\n"

    return "Timeout: Could not find answer."
```

---

## 5. Engineering Insights

### 파싱 안정성

- 에이전트 구축의 가장 큰 과제는 **출력 파싱 (Output Parsing)**입니다.
- 모델은 종종 `Action: Search[...]` 대신 `Action: search`를 출력하거나 괄호를 닫는 것을 잊어버립니다.
- **해결책**: 원시 텍스트의 정규식 파싱에 의존하기보다는 JSON 출력을 강제하는 함수 호출 (Function Calling, OpenAI) 또는 도구 사용 API (Tool Use API, Anthropic)를 사용하십시오.

### 컨텍스트 윈도우 문제

- 단계가 거듭될수록 프롬프트가 커집니다 (생각 + 행동 + 관찰 + 생각...).
- 복잡한 태스크의 경우 금방 4k/8k 제한에 도달합니다.
- **해결책**: 장기 실행 에이전트의 경우 "메모리 가지치기 (Memory Pruning)" (오래된 관찰 요약)가 필요합니다.
