[< 상위 폴더로 이동](README.md)

# FLAN (Finetuned Language Models)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**FLAN**은 Google이 발표한 연구로, "모델 크기를 키우는 것(Scaling)만큼이나, 다양한 지시문(Instruction)으로 튜닝하는 것이 중요하다"는 것을 증명한 모델입니다.

### 역사 (History)

- **논문**: "Finetuned Language Models Are Zero-Shot Learners" (Wei et al., ICLR 2022).
- **영향**: 단순히 다음 단어를 예측하는 것보다, "번역해", "요약해" 같은 명시적인 지시를 학습시키는 **Instruction Tuning**의 효용성을 널리 알렸습니다.

### 주요 특징 (Key Characteristics)

- **메타 태스크 학습**: 수십 개의 NLP 데이터셋을 "지시문(Instruction) + 입력 -> 출력" 형태로 템플릿화하여 학습했습니다.
- **Zero-shot 일반화**: 학습하지 않은 새로운 유형의 지시문도 이해하고 수행하는 능력이 생겼습니다.

---

## 2. 데이터셋 구성 (Data Construction)

다양한 기존 NLP 데이터셋을 자연어 템플릿으로 변환합니다.

- **원천 데이터 (NLI)**: 전제(P), 가설(H), 라벨(함의/모순).
- **FLAN 템플릿 1**:
  - 입력: "전제: {P}. 가설: {H}. 가설이 전제로부터 도출되나요?"
  - 출력: "예" 또는 "아니오".
- **FLAN 템플릿 2**:
  - 입력: "{P}라는 문장을 읽었어. {H}가 참일까?"
  - 출력: "그렇다" 또는 "아니다".

---

## 3. 시각적 다이어그램

```mermaid
graph TD
    Raw[Raw Datasets\n(Translation, QA, Logic)] --> Templates[Template Engineering\n(Add Instructions)]
    Templates --> Tasks[Instruction Tuining Datasets]
    Tasks --> LLM[Pre-trained LLM]
    LLM -- Fine-tuning --> FLAN[FLAN Model]
    FLAN --> Unseen[Perform Unseen Tasks]
```
