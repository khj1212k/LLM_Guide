[< 상위 폴더로 이동](README.md)

# LoRA (Low-Rank Adaptation)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**LoRA**는 거대 언어 모델(LLM)을 전체 미세 조정(Full Fine-tuning)하는 대신, 일부 파라미터만 학습시키는 **PEFT(Parameter Efficient Fine-Tuning, 효율적 파라미터 튜닝)** 기법의 대표주자입니다.

### 역사 (History)

- **논문**: "LoRA: Low-Rank Adaptation of Large Language Models" (Hu et al., Microsoft, 2021).
- **문제점**: GPT-3 같은 거대 모델을 파인 튜닝하려면 전체 가중치(175B개)를 업데이트해야 하는데, 이는 엄청난 GPU 메모리와 저장 공간을 요구했습니다.
- **해결책**: 가중치 변화량($\Delta W$)을 두 개의 작은 저랭크(Low-Rank) 행렬의 곱($A \times B$)으로 근사하자!

### 주요 특징 (Key Characteristics)

- **효율성**: 학습 파라미터 수를 10,000분의 1 수준으로 줄입니다. (VRAM 절약).
- **성능**: Full Fine-tuning과 거의 대등한 성능을 보입니다.
- **모듈화**: 베이스 모델은 그대로 두고, 어댑터(Adapter) 파일(수십 MB)만 갈아 끼우면 다른 작업을 수행할 수 있습니다.

---

## 2. 작동 원리 (Operating Principle)

학습된 가중치 행렬 $W$를 고정(Freeze)하고, 변화량 $\Delta W$를 다음과 같이 분해합니다.

$$ W' = W + \Delta W = W + BA $$

- $W$: 원래 가중치 ($d \times k$). 고정됨.
- $B$: $d \times r$. 학습 가능. (0으로 초기화)
- $A$: $r \times k$. 학습 가능. (랜덤 초기화)
- $r$: 랭크(Rank). 매우 작은 수 (예: 8, 16, 64).

입력 $x$가 들어오면:
$$ h = Wx + BAx $$
두 경로의 결과를 더해서 출력합니다.

---

## 3. 시각적 다이어그램

```mermaid
graph TD
    Input[Input x]

    subgraph "Pre-trained Weights (Frozen)"
    W[Weight W]
    end

    subgraph "LoRA Adapter (Trainable)"
    A[Matrix A]
    B[Matrix B]
    end

    Input --> W --> Out1[Wx]
    Input --> A --> B --> Out2[BAx]

    Out1 --> Sum((+))
    Out2 --> Sum
    Sum --> Output[h]
```
