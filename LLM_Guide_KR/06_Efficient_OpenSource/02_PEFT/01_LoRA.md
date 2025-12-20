[< 상위 폴더로 이동](README.md)

# LoRA (Low-Rank Adaptation)

## 1. 상세 설명

### 정의

**LoRA**는 사전 학습된 모델의 가중치를 동결하고, 학습 가능한 랭크 분해(rank decomposition) 행렬을 주입하는 PEFT (파라미터 효율적 미세 조정) 기법입니다.

### 내재적 차원 가설 (Intrinsic Dimension Hypothesis)

미세 조정 중 가중치의 변화($\Delta W$)는 낮은 "내재적 랭크(intrinsic rank)"를 가진다는 가설입니다. 즉, 고차원 행렬 전체를 업데이트할 필요가 없습니다.

---

## 2. 동작 원리

### 저랭크 분해 (Low-Rank Decomposition)

사전 학습된 가중치 행렬 $W_0 \in \mathbb{R}^{d \times k}$에 대해, 업데이트는 다음과 같이 제한됩니다:
$$ W = W_0 + \Delta W = W_0 + BA $$
여기서 $B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times k}$이며 랭크 $r \ll \min(d, k)$입니다.

- **순전파 (Forward Pass)**:
  $$ h = W_0 x + BA x $$
- **초기화**: $A$는 무작위 가우시안, $B$는 0으로 초기화합니다. 따라서 시작 시 $\Delta W = 0$입니다.
- **스케일링**: $\Delta W x = \frac{\alpha}{r} BA x$. $\alpha$ (알파)를 튜닝하는 것은 학습률을 튜닝하는 것과 유사한 효과를 냅니다.

---

## 3. 장점

| 측면              | 전체 미세 조정 (Full Fine-Tuning)         | LoRA (r=16)                         |
| :---------------- | :---------------------------------------- | :---------------------------------- |
| **학습 파라미터** | 100%                                      | **< 0.1%**                          |
| **메모리 (VRAM)** | 높음 (모든 가중치에 대한 옵티마이저 상태) | **낮음** (A, B에 대해서만 필요)     |
| **저장 용량**     | 체크포인트 = 모델 크기 (GB 단위)          | 체크포인트 = 어댑터 (MB 단위)       |
| **추론**          | 오버헤드 없음 (병합 시)                   | 오버헤드 없음 ($W = W_0 + BA$ 계산) |

### 시각화 다이어그램

```mermaid
graph TD
    subgraph "LoRA Architecture"
        direction TB

        %% Input/Output
        Input["Input x"]
        Output["Output h"]

        %% Paths
        subgraph "Frozen Path"
            W0["Frozen Pretrained Weights W0<br>(d x k)"]
        end

        subgraph "Trainable Adapter Path"
            A["LoRA A<br>(Rank r, d x r)"]
            B["LoRA B<br>(Rank r, r x k)"]
            Scale["Scaling<br>(α / r)"]
        end

        %% Flow
        Input --> W0
        Input --> A
        A --> B
        B --> Scale

        %% Combination
        Sum((+))
        W0 --> Sum
        Scale --> Sum
        Sum --> Output
    end

    %% Styling
    style W0 fill:#e1f5fe,stroke:#0277bd
    style A fill:#fff9c4,stroke:#fbc02d
    style B fill:#fff9c4,stroke:#fbc02d
    style Sum fill:#f5f5f5,stroke:#333,circle
```

---

## 4. 구현 코드 (PyTorch)

**LoRA 선형 레이어** 구현.

```python
import torch
import torch.nn as nn
import math

class LoRALayer(nn.Module):
    def __init__(self, in_features, out_features, rank=16, alpha=32):
        super().__init__()
        # 1. 표준 선형 레이어 (동결됨)
        self.linear = nn.Linear(in_features, out_features)
        self.linear.weight.requires_grad = False

        # 2. LoRA 행렬 (학습 가능)
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        self.scale = alpha / rank
        self.reset_parameters()

    def reset_parameters(self):
        # A는 가우시안, B는 0으로 초기화
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        # h = Wx + (BA)x * scale
        original_output = self.linear(x)
        lora_output = (x @ self.lora_A.T @ self.lora_B.T) * self.scale
        return original_output + lora_output
```

---

## 5. Engineering Insights

### 랭크 ($r$) vs 알파 ($\alpha$)

- **랭크**: 어댑터의 용량을 결정합니다. 7B 모델의 경우 $r=8$ 또는 $r=16$이 표준입니다.
- **알파**: 스케일링 팩터입니다.
  - `alpha`가 높으면, LoRA 업데이트가 기본 모델에 비해 더 강력한 영향을 미칩니다.
  - **경험 법칙**: `alpha = 2 * r`로 설정합니다 (예: $r=16, \alpha=32$).

### 가중치 병합 (Merging Weights)

- 배포를 위해 LoRA 가중치를 기본 모델에 **병합**하여 추론 지연 시간을 제거합니다.
- $W_{merged} = W_0 + \frac{\alpha}{r} BA$.
- 이렇게 하면 모델 아키텍처가 원래 상태로 복원되므로 추론을 위한 별도의 코드가 필요하지 않습니다.
