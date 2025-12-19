[< 상위 폴더로 이동](README.md)

# 스케일링 법칙 (Scaling Laws)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**스케일링 법칙**은 LLM의 성능(Loss)이 모델 크기(N), 데이터셋 크기(D), 연산량(C)과 **멱법칙(Power Law)** 관계를 가지며 예측 가능함을 나타내는 법칙입니다.

### 역사 (History)

- **Kaplan et al. (OpenAI, 2020)**: "모델을 키우는 게 짱이다." (GPT-3 탄생의 근거).
- **Chinchilla (DeepMind, 2022)**: "아니다, 데이터도 같이 키워야 한다." (오늘날 LLM 학습의 표준).

---

## 2. 작동 원리 (Operating Principle)

### A. Kaplan's Power Law

OpenAI 연구진은 테스트 손실(Loss) $L$이 컴퓨팅 자원 $C$, 데이터 크기 $D$, 파라미터 수 $N$에 대해 다음과 같이 감소함을 발견했습니다.

$$ L(N) \approx (N_c / N)^\alpha $$
$$ L(D) \approx (D_c / D)^\beta $$
$$ L(C) \approx (C_c / C)^\gamma $$

- $N_c, D_c, C_c$는 상수.
- $\alpha, \beta, \gamma$는 스케일링 계수. (일반적으로 $\alpha \approx 0.076, \beta \approx 0.095$)
- **의미**: 모델 크기를 10배 키우면 Loss가 선형적으로 줄어드는 게 아니라, 지수적으로 감소한다.

### B. Chinchilla Optimality (Compute-Optimal Frontier)

DeepMind는 "주어진 예산(FLOPs) 내에서 최적의 모델 크기와 데이터 양은 무엇인가?"를 연구했습니다.

$$ N*{opt} \propto C^a, \quad D*{opt} \propto C^b $$
$$ \text{where } a \approx 0.5, b \approx 0.5 $$

- **결론**: 컴퓨팅 예산이 10배 늘어나면, **모델 크기도 $\approx$3.16배, 데이터 양도 $\approx$3.16배** 늘려야 최적이다.
- **황금 비율**: **파라미터 1개당 토큰 20개** ($D \approx 20N$).
  - 기존 GPT-3(175B)는 300B 토큰만 학습했으므로 "덜 훈련된(Undertrained)" 상태였다.
  - LLaMA(65B)는 1.4T 토큰을 학습하여, 훨씬 작지만 더 강력한 성능을 냈다.

---

## 3. 시각적 다이어그램

```mermaid
graph TD
    subgraph "Scaling Factors"
    N[Model Parameters (N)]
    D[Dataset Size (D)]
    C[Compute Cost (C)]
    end

    N & D & C --> PowerLaw["Power Law Function\nL(x) ~ 1/x^a"]
    PowerLaw --> Loss[Test Loss (Cross Entropy)]

    subgraph "Chinchilla Recipe"
    Budget[Total Compute Budget] --> Allocation
    Allocation -- "50%" --> Size[Increase Model Size]
    Allocation -- "50%" --> Data[Increase Tokens]
    end
```
