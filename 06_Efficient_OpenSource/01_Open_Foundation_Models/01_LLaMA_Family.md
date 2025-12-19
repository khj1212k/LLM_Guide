[< 상위 폴더로 이동](README.md)

# LLaMA Family (Meta)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**LLaMA (Large Language Model Meta AI)**는 Meta(구 Facebook)가 공개한 오픈형 언어 모델 시리즈입니다. "가장 크지 않아도(Not the largest), 가장 잘 학습된(Best-trained) 모델"을 지향하며 오픈소스 생태계 폭발의 기폭제가 되었습니다.

### 역사 (History)

- **LLaMA 1 (2023.2)**: 7B~65B 크기. GPT-3(175B)보다 훨씬 작지만 더 많은 데이터(1T~1.4T 토큰)로 학습하여 성능을 능가함을 증명(Chinchilla Optimal). 단, 비상업적 라이선스.
- **LLaMA 2 (2023.7)**: 상업적 이용 가능(오픈 라이선스). 2T 토큰 학습. RLHF 적용된 Chat 모델 공개.
- **LLaMA 3 (2024.4)**: 8B, 70B 모델. 15T(15조) 토큰이라는 압도적인 데이터로 학습. 동급 최강 성능(SOTA).

### 주요 특징 (Key Characteristics)

- **공개된 가중치 (Open Weights)**: 모델의 파라미터를 연구자들에게 공개하여, Alpaca, Vicuna 등 수많은 파생 모델의 기반(Base Model)이 되었습니다.
- **효율적인 구조**: RoPE(Rotary Positional Embeddings), SwiGLU, RMSNorm 등 최신 트랜스포머 기술을 모두 적용.

---

## 2. 모델 스펙 비교

| 모델        | 파라미터          | 학습 데이터 토큰 | 컨텍스트 길이  | 특징                             |
| :---------- | :---------------- | :--------------- | :------------- | :------------------------------- |
| **LLaMA 1** | 7B, 13B, 33B, 65B | 1.0T ~ 1.4T      | 2k             | 오픈 LLM의 시작.                 |
| **LLaMA 2** | 7B, 13B, 70B      | 2.0T             | 4k             | 상업적 이용 가능. RLHF 적용.     |
| **LLaMA 3** | 8B, 70B, 400B+    | 15.0T            | 8k (확장 가능) | 압도적인 데이터 양. 매우 똑똑함. |

---

## 3. 파생 모델 (Derivatives)

LLaMA가 공개되자마자 이를 튜닝한 수많은 모델이 쏟아져 나왔습니다.

- **Alpaca (Stanford)**: LLaMA 7B + 52k GPT-4 생성 데이터 $\to$ 적은 비용으로 ChatGPT급 성능 모사.
- **Vicuna**: ShareGPT의 대화 데이터로 튜닝.
