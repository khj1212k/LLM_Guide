[< 상위 폴더로 이동](README.md)

# Perplexity AI

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**Perplexity AI**는 RAG(검색 증강 생성) 기술을 핵심으로 하는 **AI 기반 검색 엔진**입니다. 구글처럼 링크 목록을 보여주는 대신, **질문에 대한 직접적인 답변**을 생성하고 **인용 출처**를 제시합니다.

### 주요 특징 (Key Characteristics)

- **출처 인용 (Citations)**: 모든 문장 끝에 정보의 출처(URL)를 명시. 사용자가 원본을 검증 가능.
- **실시간 웹 검색**: 질문에 따라 실시간으로 웹을 검색하여 최신 정보를 반영.
- **Pro Search**: 사용자에게 확인 질문(Follow-up Question)을 하며 단계적으로 심층 검색 수행.

---

## 2. 자체 모델 (Sonar)

Perplexity는 자체 LLM인 **Sonar**를 개발하여 사용합니다.

- **Sonar Small / Large**: RAG 파이프라인에 최적화된 모델. 속도와 정확성의 균형.
- **다중 모델 지원**: GPT-4, Claude 등 외부 모델도 선택적으로 사용 가능.

---

## 3. 기존 검색과의 비교

| 특징          | 구글 검색                   | Perplexity              |
| :------------ | :-------------------------- | :---------------------- |
| **결과 형태** | 링크 목록 (Blue Links)      | 자연어 답변 + 인용      |
| **정보 취합** | 사용자가 직접 클릭하여 비교 | AI가 대신 요약하여 제공 |
| **최신성**    | 매우 높음                   | 실시간 검색으로 높음    |
| **환각 위험** | 해당 없음                   | 존재 (출처 확인 필수)   |

---

## 4. 시각적 다이어그램

```mermaid
graph LR
    User[User Question] --> Clarify{Need Clarification?}
    Clarify -- Yes --> FollowUp[Ask Follow-up]
    FollowUp --> User

    Clarify -- No --> Search[Real-time Web Search]
    Search --> Sources[Relevant Sources]
    Sources --> LLM[Sonar / GPT-4]
    LLM --> Answer[Answer with Citations]
```
