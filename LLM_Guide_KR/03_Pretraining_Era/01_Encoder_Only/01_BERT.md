[< 상위 폴더로 이동](README.md)

# BERT (Bidirectional Encoder Representations from Transformers)

## 1. 상세 설명

### 정의

**BERT**는 2018년 Google이 발표한 모델입니다. **트랜스포머 인코더 (Transformer Encoder)**를 쌓아 올려 텍스트의 **양방향 (Bidirectional)** 문맥을 이해합니다.

### 역사

- **논문**: "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" (Devlin et al., 2018).
- **영향**: "사전 학습 + 미세 조정 (Pre-training + Fine-tuning)" 패러다임을 확립했으며, 흔히 NLP의 "ImageNet 모먼트"라고 불립니다.

---

## 2. 동작 원리

### A. 입력 표현 (Input Representation)

BERT는 세 가지 임베딩을 결합합니다:
$$ Input = TokenEmb + SegmentEmb + PosEmb $$

1.  **토큰 임베딩**: WordPiece 벡터.
2.  **세그먼트 임베딩**: 문장 A와 문장 B를 구분합니다.
3.  **포지션 임베딩**: 학습 가능한 위치 벡터입니다.

### B. 사전 학습 목표 (Pre-training Objectives)

#### 1. MLM (Masked Language Modeling, 마스크 언어 모델링)

문맥을 이해하기 위한 "빈칸 채우기 (Cloze Task)" 문제입니다.

- 토큰의 15%를 선택합니다.
  - 80%: `[MASK]`로 교체.
  - 10%: 무작위 단어로 교체 (노이즈).
  - 10%: 원본 유지 (미세 조정 분포와 맞추기 위함).

#### 2. NSP (Next Sentence Prediction, 다음 문장 예측)

문장 간의 관계를 예측합니다.

- 입력: `[CLS] Sent A [SEP] Sent B`
- 목표: 분류 `IsNext` / `NotNext`.
- _참고_: 이후 모델들 (RoBERTa)은 NSP가 필수적이지 않다는 것을 증명했습니다.

---

## 3. 미세 조정 전략 (Fine-tuning Strategies)

다양한 태스크에 대한 입력/출력 스키마 비교:

| 태스크                    | 입력                      | 출력                                   |
| :------------------------ | :------------------------ | :------------------------------------- |
| **감정 분석 (Sentiment)** | `[CLS] Review`            | `[CLS]` 벡터 $\to$ 긍정/부정           |
| **QA (SQuAD)**            | `[CLS] Q [SEP] Paragraph` | Paragraph 내의 `Start/End` 인덱스 예측 |
| **NER (개체명 인식)**     | `[CLS] Sentence`          | 각 토큰 벡터 분류                      |

### 시각화 다이어그램

```mermaid
graph TD
    subgraph "BERT Pre-training (Masked LM)"
        direction TB

        %% Input
        subgraph "Input Sequence"
            I1["[CLS]"]
            I2["the"]
            I3["man"]
            I4["[MASK]"]
            I5["to"]
            I6["store"]
        end

        %% Transformer Encoder
        subgraph "Bidirectional Transformer Encoder"
            Enc["Standard Transformer Layers<br>(Self-Attention allows ◀️▶️ access)"]
        end

        I1 --> Enc
        I2 --> Enc
        I3 --> Enc
        I4 --> Enc
        I5 --> Enc
        I6 --> Enc

        %% Output
        subgraph "Output Predictions"
            O4["Output Vector<br>for [MASK]"]
            Softmax["Softmax Layer"]
            Pred["Prediction:<br>'went'"]
        end

        Enc -.-> |"Context from all tokens"| O4
        O4 --> Softmax --> Pred
    end

    %% Styling
    style I4 fill:#ffccbc,stroke:#ff5722
    style Pred fill:#e8f5e9,stroke:#2e7d32
    style Enc fill:#e1f5fe,stroke:#0277bd
```

---

## 4. 구현 코드 (PyTorch)

**MLM 마스킹** 로직.

```python
import torch

def mask_tokens(inputs: torch.Tensor, tokenizer, mlm_probability=0.15):
    """
    마스크 언어 모델링을 위한 마스킹된 토큰 입력/라벨 준비: 80% MASK, 10% 무작위, 10% 원본.
    """
    labels = inputs.clone()

    # 1. 마스크 배열 생성
    probability_matrix = torch.full(labels.shape, mlm_probability)

    # 특수 토큰 (CLS, SEP, PAD)은 마스킹되지 않아야 함
    special_tokens_mask = [
        tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True)
        for val in labels.tolist()
    ]
    probability_matrix.masked_fill_(torch.tensor(special_tokens_mask, dtype=torch.bool), value=0.0)

    # 2. 마스크 인덱스 샘플링
    masked_indices = torch.bernoulli(probability_matrix).bool()
    labels[~masked_indices] = -100  # 마스킹된 토큰에 대해서만 손실 계산

    # 80%를 [MASK]로 교체
    indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
    inputs[indices_replaced] = tokenizer.convert_tokens_to_ids(tokenizer.mask_token)

    # 10%를 무작위 단어로 교체
    indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
    random_words = torch.randint(len(tokenizer), labels.shape, dtype=torch.long)
    inputs[indices_random] = random_words[indices_random]

    # 나머지 10%는 원본 유지 (하지만 손실 계산을 위해 라벨은 보존)

    return inputs, labels
```

---

## 5. Engineering Insights

### 사전 학습 비용

- BERT-Large는 64개의 TPU에서 4일 동안 학습되었습니다.
- **배치 크기가 중요함**: BERT는 큰 배치 크기 (256 시퀀스 $\times$ 512 토큰 = 128k 토큰/스텝)를 사용합니다. 큰 배치는 트랜스포머의 기울기를 안정화합니다.

### 표현의 발산 (Divergence of Representation)

- **비등방성(Anisotropy) 문제**: BERT 임베딩은 벡터 공간에서 좁은 원뿔(cone) 영역에 몰려 있는 경향이 있습니다 (균일하게 분포하지 않음).
- 이는 두 무작위 단어 간의 `코사인 유사도`가 종종 높게(예: 0.9) 나와서, 미세 조정 없는 원시 BERT 임베딩은 의미론적 검색에 적합하지 않음을 의미합니다.
- **해결책**: **SimCSE** 또는 **Sentence-BERT** (대조 학습)를 사용하여 분포를 수정하십시오.
