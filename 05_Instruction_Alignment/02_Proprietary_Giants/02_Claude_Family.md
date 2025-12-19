[< 상위 폴더로 이동](README.md)

# Claude Family (Anthropic)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**Claude**는 前 OpenAI 연구진들이 창업한 **Anthropic**에서 만든 LLM 시리즈입니다. "도움이 되고, 정직하며, 무해한(Helpful, Honest, and Harmless)" AI를 표방하며, 특히 **안전성(Safety)**에 중점을 둡니다.

### 주요 특징 (Key Characteristics)

- **Constitutional AI (헌법적 AI)**: 사람이 일일이 피드백(RLHF)을 주는 대신, "불법적이거나 윤리적이지 않은 행동을 하지 말라"는 '헌법(규칙)'을 주고, AI가 스스로 자기 검열을 통해 학습하도록 하는 RLAIF(RL from AI Feedback) 방법론을 사용합니다.
- **긴 문맥 (Long Context)**: 200k 토큰(책 500쪽 분량) 이상의 매우 긴 입력을 한 번에 처리하는 능력이 탁월합니다. "Needle in a Haystack" (긴 글에서 특정 정보 찾기) 테스트에서 GPT-4보다 우위를 보이기도 했습니다.

---

## 2. 모델 라인업 (Model Family)

### Claude 3 (2024)

1.  **Opus**: 가장 강력한 모델. 복잡한 추론과 코딩에 강함. GPT-4와 대등하거나 능가.
2.  **Sonnet**: 균형 잡힌 모델. 엔터프라이즈(기업용) 표준. 빠르고 똑똑함.
3.  **Haiku**: 매우 빠르고 저렴한 모델. 단순 요약이나 챗봇에 적합.

---

## 3. 강점 (Strengths)

- **자연스러운 문체**: GPT 특유의 기계적인 말투("As an AI model...")가 덜하고, 문학적/창의적 글쓰기에 강점이 있습니다.
- **덜 거절함 (Less Refusal)**: 안전장치가 너무 과해서 정상적인 질문도 거절하던 초기 문제(False Refusal)를 대폭 개선했습니다.
