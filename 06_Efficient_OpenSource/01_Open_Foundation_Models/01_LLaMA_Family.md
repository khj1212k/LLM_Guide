[< 상위 폴더로 이동](README.md)

# LLaMA Family (Meta)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**LLaMA (Large Language Model Meta AI)**는 Meta가 공개한 오픈형 언어 모델입니다. "가장 크지 않아도, 가장 잘 학습된(Best-trained) 모델"을 지향하며 오픈소스 모델의 표준이 되었습니다.

### 역사 (History)

- **LLaMA 1**: Chinchilla 법칙을 증명. 비상업적.
- **LLaMA 2**: 상업적 이용 허용. RLHF Chat 모델 공개.
- **LLaMA 3**: 15T 토큰 학습. 8B 모델이 GPT-3.5를 능가.

---

## 2. 핵심 아키텍처 (Architecture Details)

LLaMA는 기존 트랜스포머에서 **안정성**과 **성능**을 높이기 위해 세 가지 주요 변화를 주었습니다.

### A. Pre-normalization (RMSNorm)

입력을 정규화할 때 평균을 빼지 않고 제곱평균제곱근(RMS)만으로 정규화합니다. 연산 속도가 빠르고 학습이 안정적입니다.
$$ \bar{a}\_i = \frac{a_i}{\text{RMS}(a)} g_i, \quad \text{where } \text{RMS}(a) = \sqrt{\frac{1}{n} \sum a_i^2} $$
(LayerNorm보다 연산량이 적음)

### B. SwiGLU Activation

ReLU 대신 Swish와 GLU를 결합한 함수를 FFN(Feed Forward Network)에 사용합니다.
$$ \text{SwiGLU}(x, W, V, b, c) = \text{Swish}\_\beta(xW + b) \otimes (xV + c) $$
(성능이 더 좋음이 실험적으로 증명됨)

### C. RoPE (Rotary Positional Embeddings)

절대 위치 임베딩 대신, Query와 Key 벡터를 회전시켜 상대적 위치 정보를 주입합니다. 긴 문맥 처리에 유리합니다.

---

## 3. 모델 스펙 비교

| 모델        | 파라미터 | 학습 데이터    | Context | 특징                                    |
| :---------- | :------- | :------------- | :------ | :-------------------------------------- |
| **LLaMA 1** | 7B-65B   | 1.4T Tokens    | 2k      | 오픈 소스 LLM의 시조새                  |
| **LLaMA 2** | 7B-70B   | 2.0T Tokens    | 4k      | GQA(Grouped Query Attention) 도입 (70B) |
| **LLaMA 3** | 8B, 70B  | **15T Tokens** | 8k      | 128k 토크나이저 (효율성 $\uparrow$)     |

```mermaid
graph TD
    Input --> RMSNorm1
    RMSNorm1 --> Attn[RoPE Self-Attention]
    Attn --> Add1((+))
    Input --> Add1

    Add1 --> RMSNorm2
    RMSNorm2 --> FFN[SwiGLU FFN]
    FFN --> Add2((+))
    Add1 --> Add2

    Add2 --> Output
```
