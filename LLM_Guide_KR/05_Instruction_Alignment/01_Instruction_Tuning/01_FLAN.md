[< 상위 폴더로 이동](README.md)

# FLAN (Finetuned Language Models)

## 1. 상세 설명

### 정의

**FLAN** (Finetuned Language Net)은 Google의 연구 프로젝트로, 명령어로 표현된 데이터셋 모음에서 모델을 미세 조정하면 **보지 못한 태스크 (Unseen Tasks)**에 대한 **제로 샷 (Zero-shot)** 성능이 크게 향상됨을 증명했습니다.

### 역사

- **논문**: "Finetuned Language Models Are Zero-Shot Learners" (Wei et al., ICLR 2022).
- **영향**: **지시 튜닝 (Instruction Tuning)**을 대중화했으며, 일반화 능력을 향상시키는 유일한 방법이 규모(scale)만은 아님을 보여주었습니다.

### 주요 특징

- **명령어 템플릿**: 표준 NLP 태스크 (번역, QA, NLI)를 자연어 명령어로 변환합니다.
- **미본 태스크 일반화**: 태스크 A, B, C에 대해 학습하면 모델이 태스크 D를 한 번도 본 적이 없어도 수행할 수 있게 됩니다.

---

## 2. FLAN vs InstructGPT

| 특징            | FLAN (지시 튜닝)                  | InstructGPT (RLHF)                |
| :-------------- | :-------------------------------- | :-------------------------------- |
| **데이터 소스** | 학술 데이터셋 (SQuAD, MNLI 등)    | 인간이 작성한 프롬프트 & 피드백   |
| **목표**        | 지도 미세 조정 (SFT)              | 강화 학습 (PPO)                   |
| **목적**        | NLP 태스크 (QA, 번역)를 잘 해결함 | 개방형 채팅, 정렬(Alignment) 해결 |
| **본질**        | **태스크 일반화**                 | **선호도 정렬**                   |

---

## 3. 데이터 구축 (템플릿)

FLAN은 기존 데이터셋을 템플릿으로 감쌉니다.

**소스**: 전제 (P), 가설 (H).

- **템플릿 1**: "Premise: {P}. Hypothesis: {H}. Does the hypothesis follow from the premise?" $\to$ "Yes/No"
- **템플릿 2**: "Read this: {P}. Is {H} true?" $\to$ "True/False"
- **템플릿 3**: "Based on {P}, can we conclude {H}?"

수천 개의 이러한 패턴을 봄으로써, 모델은 특정 태스크 형식을 암기하는 것이 아니라 "지시를 따르는" **개념**을 학습합니다.

### 시각화 다이어그램

![Mermaid Diagram](../../../assets/images/mermaid_dd12ab44.png)

---

## 4. Engineering Insights

### 템플릿 다양성이 핵심

- FLAN 논문은 태스크 당 **10개 이상의 고유한 템플릿**을 사용하는 것이 중요함을 보여주었습니다.
- 한 가지 형식(예: "Translate to French: X")만 사용하면 모델이 해당 특정 문자열에 과적합됩니다.
- "Translate X", "How do you say X in French?", "French version of X:"를 섞어서 사용함으로써, 모델은 의도의 **의미(semantics)**를 학습합니다.

### "일화적 (Episodic)" vs "연속적 (Continuous)"

- FLAN 모델은 일반적으로 **일화적**입니다: 단일 명령을 처리하고 답변을 출력합니다. 기본적으로 채팅 기록을 유지하지 않습니다.
- **InstructGPT/Chat 모델**은 **연속적**인 다중 턴 대화 데이터로 학습되어 "후속 질문"을 처리할 수 있습니다.
- 챗봇에 FLAN-T5를 사용하면 LLaMA-Chat에 비해 대화 흐름이 부자연스러운 경우가 많습니다.
