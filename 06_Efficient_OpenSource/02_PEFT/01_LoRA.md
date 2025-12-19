[< 상위 폴더로 이동](README.md)

# LoRA (Low-Rank Adaptation)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**LoRA**는 대규모 언어 모델을 효율적으로 미세 조정(Fine-tuning)하기 위한 기법입니다. 사전 학습된 모델의 가중치는 **그냥 두고(Freeze)**, 그 옆에 훨씬 작은 크기의 **어댑터(Adapter)** 행렬만 학습합니다.

### 역사 (History)

- **논문**: "LoRA: Low-Rank Adaptation of Large Language Models" (Hu et al., 2021).
- **영향**: 수십 GB의 GPU 메모리가 필요하던 7B 모델 튜닝을 단일 소비자용 GPU (24GB)로 가능하게 만듦.

### 주요 특징 (Key Characteristics)

- **학습 파라미터 감소**: 0.1% 미만의 파라미터만 학습해도 풀 파인튜닝(Full Fine-tuning)에 준하는 성능.
- **저장 공간 절약**: 체크포인트 파일이 수십 GB에서 수십 MB로 줄어듦.
- **빠른 스왑**: 하나의 기본 모델 위에 여러 태스크용 LoRA 어댑터를 빠르게 교체 적용 가능.

---

## 2. 작동 원리 (Operating Principle)

### 저차원 분해 (Low-Rank Decomposition)

기존 가중치 행렬 $W_0$ (e.g., 4096 x 4096)에 대한 업데이트 $\Delta W$를 직접 학습하는 대신, 두 개의 훨씬 작은 행렬 $A$, $B$의 곱으로 근사합니다.

$$ W = W_0 + \Delta W \approx W_0 + BA $$

- $A$: (rank x d_model) 행렬
- $B$: (d_model x rank) 행렬
- **rank**: 보통 4, 8, 16 등 매우 작은 값.

---

## 3. 시각적 다이어그램

```mermaid
graph LR
    Input --> W0[Frozen Weights W0]
    Input --> A[LoRA: A Matrix]
    A --> B[LoRA: B Matrix]

    W0 --> Add((+))
    B --> Add
    Add --> Output
```
