[< 상위 폴더로 이동](README.md)

# LoRA (Low-Rank Adaptation)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**LoRA**는 LLM의 모든 파라미터를 수정하는 대신, **저랭크(Low-Rank) 행렬** 두 개만 학습시켜서 원본 모델에 더해주는 PEFT(Parameter Efficient Fine-Tuning) 기법입니다.

### 핵심 가설 (Intrinsic Dimension Hypothesis)

"거대 모델이 학습하는 변화량은 사실 매우 낮은 차원(Low Intrinsic Dimension)에 존재한다."
즉, 1750억 개의 파라미터를 다 바꿀 필요 없이, 핵심적인 변화 방향 몇 개만 찾아내면 된다는 가설입니다.

---

## 2. 수식적 원리 (Mathematical Formulation)

### Low-Rank Decomposition

사전 학습된 가중치 $W_0 \in \mathbb{R}^{d \times k}$는 고정(Freeze)합니다.
변화량 $\Delta W$를 두 행렬 $B \in \mathbb{R}^{d \times r}$와 $A \in \mathbb{R}^{r \times k}$의 곱으로 정의합니다. ($r \ll \min(d, k)$).

$$ h = W_0 x + \Delta W x = W_0 x + BAx $$

- **$A$ 초기화**: 정규분포(Gaussian).
- **$B$ 초기화**: 0 (Zero).
- **학습 시작 시**: $\Delta W = BA = 0$이므로, 초기에는 원본 모델과 출력이 동일합니다.

### Scaling Factor ($\alpha$)

$$ \Delta W x = \frac{\alpha}{r} BAx $$

- 학습 안정성을 위해 $\alpha/r$ 상수로 스케일링합니다. 보통 $\alpha$는 $r$과 같거나 2배 정도로 설정합니다.

---

## 3. 메모리 효율성

| 구분              | Full Fine-Tuning               | LoRA (r=16)                                  |
| :---------------- | :----------------------------- | :------------------------------------------- |
| **학습 파라미터** | 100% (175B)                    | **< 0.1%** (몇 MB 수준)                      |
| **VRAM**          | 매우 큼 (Optimizer state 포함) | **매우 작음** (Optimizer state가 작음)       |
| **추론 속도**     | 동일                           | 동일 (학습 후 $W = W_0 + BA$로 합칠 수 있음) |

```mermaid
graph TD
    Input[Input x]

    subgraph "Forward Pass"
    Frozen[Pre-trained W_0]
    Adapter[Adapter BA]

    Input --> Frozen --> Out1
    Input --> Adapter --> Out2
    end

    Out1 --> Add((+))
    Out2 --> Add
    Add --> Output[h]

    style Frozen fill:#eee,stroke:#333
    style Adapter fill:#f9f,stroke:#333
```
