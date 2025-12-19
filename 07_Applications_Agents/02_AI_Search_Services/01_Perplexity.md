[< 상위 폴더로 이동](README.md)

# Perplexity (AI Search)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**Perplexity**는 "답변 엔진(Answer Engine)"을 표방하는 AI 검색 서비스입니다. 기존 구글 검색처럼 "링크의 목록"을 주는 것이 아니라, 여러 웹페이지를 읽고 종합하여 **"직접적인 답변과 출처(Citations)"**를 제공합니다.

### 주요 특징 (Key Characteristics)

- **RAG의 상용화 끝판왕**: RAG 기술을 검색 엔진 규모로 가장 성공적으로 적용한 사례입니다.
- **실시간성**: 항상 최신 웹 문서를 검색하므로, ChatGPT(무료 버전)가 모르는 최신 뉴스도 답변할 수 있습니다.
- **투명성**: 답변의 각 문장마다 `[1]`, `[2]`와 같이 각주를 달아, 정보의 출처를 명확히 밝힙니다.

---

## 2. 작동 방식 (How it works)

사용자가 "이번 주말 서울 날씨 어때?"라고 물으면:

1.  **계획 (Planning)**: 질문을 이해하고 필요한 검색 쿼리를 여러 개 생성합니다 (예: "서울 주말 날씨 예보", "서울 비 올 확률").
2.  **검색 (Searching)**: 구글/빙 검색 API를 사용해 수십 개의 웹페이지를 긁어옵니다.
3.  **독해 및 추출 (Reading)**: 가져온 페이지에서 핵심 내용을 빠르게 읽고 추출합니다.
4.  **작성 (Writing)**: LLM(GPT-4, Claude, 자체 모델 Sonar 등)이 추출된 정보를 바탕으로 요약된 답변을 작성합니다.

---

## 3. 모델 (Model)

- **Sonar**: Perplexity가 오픈소스 모델(LLaMA, Mistral)을 기반으로 검색에 특화되도록 파인 튜닝한 자체 모델입니다.
- **Pro Search**: 복잡한 질문에 대해 모델이 "추가 질문"을 던지며 심층적으로 탐구하는 모드입니다.

```mermaid
graph TD
    User[Query] --> Planner[Query Planner]
    Planner --> Search1[Search Engine]
    Planner --> Search2[News API]

    Search1 --> Results
    Search2 --> Results

    Results --> Reader[Content Extractor]
    Reader --> WRITER[LLM (Synthesis)]
    WRITER --> Output[Final Answer with Citations]
```
