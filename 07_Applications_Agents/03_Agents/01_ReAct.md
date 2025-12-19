[< 상위 폴더로 이동](README.md)

# AI 에이전트 (Agents: ReAct & AutoGPT)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**AI 에이전트(Agent)**는 단순히 질문에 답하는 것을 넘어, **스스로 도구(Tool)를 사용하고 계획(Plan)을 세워 행동(Action)하는** 자율적인 AI 시스템입니다. LLM이 '두뇌'라면, 에이전트는 '손발'이 달린 시스템입니다.

### 역사 (History)

- **ReAct (2022)**: Reason(추론)과 Act(행동)를 번갈아 수행하는 프롬프팅 기법.
- **AutoGPT (2023)**: "목표"만 주면 스스로 하위 태스크를 만들고 실행하는 오픈소스 프로젝트. 깃허브 스타 수가 폭발하며 '에이전트 붐'을 일으킴.

---

## 2. ReAct (Reason + Act)

단순히 행동만 하거나 추론만 하는 것보다, 두 과정을 결합했을 때 훨씬 똑똑하게 돕니다.

- **Thought**: "사용자가 날씨를 물어봤으니, 날씨 API를 찾아야겠다." (추론)
- **Action**: `Search(weather in Seoul)` (행동)
- **Observation**: "일기예보: 맑음, 25도." (관찰)
- **Thought**: "정보를 찾았으니 이제 답변해야겠다." (추론)
- **Action**: "서울은 오늘 맑습니다." (최종 답변)

---

## 3. AutoGPT (자율 에이전트)

사용자가 "내 아이스크림 가게를 홍보해서 매출을 올려줘"라고만 말하면:

1.  시장 조사를 위해 구글 검색을 합니다.
2.  트위터 봇을 만들어 홍보 글을 작성합니다.
3.  파일을 생성하여 마케팅 문구를 저장합니다.
4.  ...(목표 달성 시까지 무한 루프)

> **주의**: 무한 루프에 빠지거나 API 비용을 과다하게 소모할 위험이 있어, 현재는 인간이 중간에 개입하는(Human-in-the-loop) 형태가 선호됩니다.

### 시각적 다이어그램

```mermaid
graph TD
    Goal[사용자 목표] --> Agent

    subgraph "Agent Loop"
    Agent --> Plan[계획 수립]
    Plan --> Action[도구 사용]
    Action --> Environment[웹/API/OS]
    Environment --> Observation[결과 관찰]
    Observation --> Agent
    end

    Observation -- "Goal Met?" --> Done[완료]
```
