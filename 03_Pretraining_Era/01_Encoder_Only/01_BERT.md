[< 상위 폴더로 이동](README.md)

# BERT (Bidirectional Encoder Representations from Transformers)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**BERT**는 구글이 2018년에 발표한 모델로, Transformer의 **인코더(Encoder)** 부분만을 사용하여 텍스트의 **양방향(Bidirectional)** 문맥을 깊이 있게 이해하는 모델입니다.

### 역사 (History)

- **논문**: "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" (Devlin et al., 2018).
- **영향**: 사전 학습(Pre-training) 후 미세 조정(Fine-tuning)이라는 NLP의 표준 패러다임을 정립했습니다.

---

## 2. 작동 원리 (Operating Principle)

### A. 입력 표현 (Input Representation)

BERT는 세 가지 임베딩을 합쳐서 입력을 만듭니다.
$$ Input = TokenEmb + SegmentEmb + PosEmb $$

1.  **Token Embeddings**: 단어(WordPiece) 자체의 벡터.
2.  **Segment Embeddings**: 두 문장(Pair)이 들어왔을 때, 앞 문장(A)인지 뒷 문장(B)인지 구분하는 벡터.
3.  **Position Embeddings**: 단어의 위치 정보 학습 (Learnable).

### B. Pre-training Objectives

#### 1. MLM (Masked Language Modeling)

문맥을 양방향으로 보면서 빈카을 채웁니다. (Cloze Task).

- 전체 단어의 15%를 선택.
- 선택된 단어 중:
  - 80%: `[MASK]`로 치환.
  - 10%: 랜덤 단어로 치환 (노이즈 주입).
  - 10%: 원래 단어 유지 (실제 데이터 분포 학습).

#### 2. NSP (Next Sentence Prediction)

문장 간의 관계를 파악합니다.

- `[CLS] 문장 A [SEP] 문장 B` 형태로 입력.
- `[CLS]` 토큰의 출력 벡터로 `IsNext` / `NotNext` 이진 분류 수행.

---

## 3. Fine-tuning 전략

사전 학습된 BERT 위에 얇은 레이어(Head) 하나만 얹어서 다양한 태스크를 풉니다.

| 태스크          | 입력                    | 출력                                     |
| :-------------- | :---------------------- | :--------------------------------------- |
| **감성 분석**   | `[CLS] 리뷰`            | `[CLS]` 벡터 $\to$ 긍정/부정 분류        |
| **질의 응답**   | `[CLS] 질문 [SEP] 지문` | 지문 내에서 정답의 `Start/End` 위치 예측 |
| **개체명 인식** | `[CLS] 문장`            | 각 토큰 벡터 $\to$ 인물/장소/시간 태깅   |

### 시각적 다이어그램

```mermaid
graph TD
    subgraph Input_Processing
    Raw["Sentence A + Sentence B"] --> Tokens["[CLS] Tok1 .. [SEP] Tok2 .. [SEP]"]
    Tokens --> Sum["Sum(Token, Segment, Pos)"]
    end

    Sum --> Encoder["Transformer Encoder (12/24 Layers)"]
    Encoder --> H["Hidden States (Last Layer)"]

    H -- "[CLS] Vector" --> NSP_Head["NSP Classifier"]
    H -- "[MASK] Vector" --> MLM_Head["Masked Word Prediction"]
```
