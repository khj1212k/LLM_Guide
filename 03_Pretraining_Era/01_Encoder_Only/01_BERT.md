[< 상위 폴더로 이동](README.md)

# BERT (Bidirectional Encoder Representations from Transformers)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**BERT**는 구글이 2018년에 발표한 모델로, Transformer의 **인코더(Encoder)** 부분만을 쌓아 올려 만든 모델입니다. 텍스트의 **양방향(Bidirectional)** 문맥을 동시에 이해하는 데 특화되어 있습니다.

### 역사 (History)

- **논문**: "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" (Devlin et al., 2018).
- **영향**: NLP의 "ImageNet Moment"라고 불리며, 사전 학습(Pre-training) 후 미세 조정(Fine-tuning)하는 패러다임을 정착시켰습니다.

### 주요 특징 (Key Characteristics)

- **양방향성**: GPT(왼쪽->오른쪽)와 달리, 문장 전체를 한 번에 보고 앞뒤 문맥을 모두 고려합니다.
- **범용성**: 문장 분류, 개체명 인식(NER), 질의응답(QA) 등 다양한 NLU(이해) 태스크에서 SOTA를 달성했습니다.

---

## 2. 학습 방법 (Operating Principle)

### A. MLM (Masked Language Modeling)

문장의 단어 중 15%를 랜덤하게 가리고(Mask), 주변 단어들을 보고 원래 단어를 맞추는 훈련입니다.

- 입력: `The man went to [MASK] store.`
- 정답: `the`

### B. NSP (Next Sentence Prediction)

두 문장이 이어지는 문장인지 아닌지를 맞추는 훈련입니다.

- 입력: `[CLS] The man went to store. [SEP] He bought a milk.`
- 정답: `IsNext`

---

## 3. 구조 아키텍처 (Architecture)

```mermaid
graph TD
    Input[Input Tokens] --> Embed[Embeddings + Position + Segment]
    Embed --> Enc1[Transformer Encoder Layer 1]
    Enc1 --> Enc2[Transformer Encoder Layer 2]
    Enc2 --> Enc3[... Layer 12/24 ...]
    Enc3 --> Output[Hidden States]

    Output -- CLS Token --> Class[Classifier (NSP / Sentiment)]
    Output -- Mask Token --> Mask[MLM Head (Predict Word)]
```
