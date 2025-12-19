[< 상위 폴더로 이동](README.md)

# 스케일링 법칙 (Scaling Laws)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**스케일링 법칙**은 LLM의 성능(Loss)이 모델 크기(N), 데이터셋 크기(D), 연산량(C)과 **멱법칙(Power Law)** 관계를 가지며 예측 가능하다는 경험적 법칙입니다.

### 역사 (History)

- **Kaplan et al. (OpenAI, 2020)**: 모델 크기가 커질수록 성능이 오르며, 데이터보다 모델 크기를 키우는 게 유리하다고 주장 (GPT-3 탄생 배경).
- **Chinchilla (DeepMind, 2022)**: Kaplan의 법칙이 최적이 아님을 증명. 데이터 양이 모델 크기에 비례해서(약 20배) 같이 커져야 효율적임을 밝힘.

### 주요 특징 (Key Characteristics)

- **예측 가능성**: 작은 모델에서의 실험 결과로 거대 모델의 성능을 예측할 수 있습니다.
- **Bigger is Better**: 특정 임계점까지는 리소스를 투입하는 만큼 성능이 나옵니다.

---

## 2. 친칠라 최적화 (Chinchilla Optimality)

DeepMind가 제안한 데이터 토큰 수와 파라미터 수의 황금 비율입니다.

$$ Tokens \approx 20 \times Parameters $$

- **예시**:
  - 7B 모델 $\to$ 최소 140B 토큰 학습 필요.
  - 65B 모델 $\to$ 최소 1.3T (1.3조) 토큰 학습 필요.
- **영향**: LLaMA 등 현대의 LLM들은 이 법칙을 따라 "더 작지만 더 오래 학습된(Overtrained)" 모델을 지향합니다.

---

## 3. 시각적 다이어그램

```mermaid
graph LR
    Resources[Compute / Data / Size] -- "Power Law" --> Performance[Performance (Loss)]

    subgraph "Kaplan (2020)"
    BigModel[Big Model + Small Data] --> Good
    end

    subgraph "Chinchilla (2022)"
    Balanced[Balanced Model + Huge Data] --> Better[Better & Efficient]
    end
```
