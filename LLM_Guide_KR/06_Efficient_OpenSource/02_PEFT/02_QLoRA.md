[< 상위 폴더로 이동](README.md)

# QLoRA (Quantized LoRA)

## 1. 상세 설명

### 정의

**QLoRA**는 4비트 양자화와 LoRA를 결합하여 성능 저하 없이 단일 소비자 GPU(예: 24GB/48GB VRAM)에서 거대 모델(예: 65B)을 미세 조정할 수 있게 해주는 기법입니다.

### 역사

- **논문**: "QLoRA: Efficient Finetuning of Quantized LLMs" (Tim Dettmers et al., 2023).

---

## 2. 핵심 혁신

### A. 4-bit NormalFloat (NF4)

표준 4비트 부동소수점/정수 양자화는 균일 분포를 가정합니다. 그러나 신경망 가중치는 보통 **정규 분포**를 따릅니다.

- **NF4**: 정규 분포의 분위수(quantiles)를 4비트 빈(bin)에 매핑하는 정보 이론적으로 최적의 데이터 타입입니다.
- 표준 선형 양자화보다 가중치의 "종 모양 곡선(bell curve)" 형태를 더 잘 포착합니다.

### B. 이중 양자화 (Double Quantization)

양자화는 나중에 역양자화(de-quantize)하기 위해 상수(스케일 팩터)를 저장해야 합니다.

- 블록 단위 양자화에서 이 상수들 자체도 메모리를 차지합니다 (예: 32비트 부동소수점).
- **이중 양자화**: 양자화 상수 자체를 다시 양자화합니다 (32비트 $\to$ 8비트).
- 파라미터 당 약 0.37비트를 절약합니다 (작지만 65B 파라미터에서는 큽니다).

### C. 페이지드 옵티마이저 (Paged Optimizers)

NVIDIA의 통합 메모리(Unified Memory) 기능을 사용합니다.

- 옵티마이저 스파이크로 인해 GPU 메모리가 부족(OOM)해지면, 옵티마이저 상태를 자동으로 **CPU RAM**으로 "페이지 아웃"합니다.
- GPU 메모리가 매우 부족한 상황에서도 학습이 가능하게 합니다.

---

## 3. 비교

| 방법               | 기본 모델 정밀도 | VRAM 요구량 (65B) | 성능              |
| :----------------- | :--------------- | :---------------- | :---------------- |
| **전체 미세 조정** | 16-bit (FP16)    | > 780 GB          | 기준선 (Baseline) |
| **LoRA**           | 16-bit (FP16)    | > 120 GB          | 기준선과 일치     |
| **QLoRA**          | **4-bit (NF4)**  | **< 48 GB**       | **기준선과 일치** |

### 시각화 다이어그램

```mermaid
graph TD
    Input[Input] --> QWeight[4-bit Quantized Weights<br>(Frozen)]
    QWeight -- Dequantize --> FP16[FP16 Computation]
    Input --> LoraA[LoRA A<br>(FP16 Trainable)]
    LoraA --> LoraB[LoRA B<br>(FP16 Trainable)]
    FP16 --> Sum((+))
    LoraB --> Sum
    Sum --> Output[Output]

    style QWeight fill:#ddd,stroke:#333
    style LoraA fill:#cfc,stroke:#333
    style LoraB fill:#cfc,stroke:#333
```

---

## 4. 구현 로직

4비트 양자화를 위한 단순화된 로직.

```python
def quantize_4bit(tensor):
    # 1. 텐서를 [-1, 1]로 정규화 (절대값 최대값으로 나눔)
    abs_max = tensor.abs().max()
    scale = abs_max / 7.0  # 4비트 범위는 대략 [-7, 7]

    # 2. 가장 가까운 정수로 반올림
    quantized = (tensor / scale).round().clamp(-7, 7).to(torch.int8)

    return quantized, scale

def dequantize_4bit(quantized, scale):
    return quantized.float() * scale
```

---

## 5. Engineering Insights

### 학습 속도에 미치는 영향

- QLoRA는 **VRAM**을 절약하지만, 시간 측면에서는 LoRA보다 **느립니다**.
- **이유**: 모델 가중치는 4비트로 저장되지만, 모든 행렬 곱셈(순전파/역전파)을 위해 BF16으로 역양자화해야 하므로 연산 오버헤드가 발생합니다.

### 정밀도 손실

- NF4는 매우 견고하지만, 사실상 "손실 압축"입니다.
- 미미하지만 16비트 LoRA에 비해 약간의 성능 저하가 있을 수 있습니다.
- 대부분의 애플리케이션(채팅, RAG)에서 이는 더 큰 모델을 실행할 수 있는 능력(예: 70B QLoRA > 13B FP16)에 비하면 무시할 수 있는 수준입니다.
