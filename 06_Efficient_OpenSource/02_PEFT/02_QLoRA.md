[< 상위 폴더로 이동](README.md)

# QLoRA (Quantized LoRA)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**QLoRA**는 LoRA에 **양자화(Quantization)** 기술을 더해 메모리 효율을 극대화한 방법입니다. "소비자용 GPU(단일 24GB 카드)에서 65B 모델을 파인 튜닝"할 수 있게 만든 혁신적인 기법입니다.

### 역사 (History)

- **논문**: "QLoRA: Efficient Finetuning of Quantized LLMs" (Dettmers et al., 2023).
- **배경**: LoRA가 연산량은 줄여줬지만, 베이스 모델(16-bit) 자체를 GPU에 올리는 메모리 부담은 여전했습니다.

### 주요 특징 (Key Characteristics)

- **4-bit NormalFloat (NF4)**: 정보 손실을 최소화하면서 가중치를 4비트로 압축하는 새로운 데이터 타입을 제안했습니다.
- **이중 양자화 (Double Quantization)**: 양자화 상수를 한 번 더 양자화하여 메모리를 쥐어짜 냅니다.
- **Paged Optimizer**: GPU 메모리가 부족할 때 CPU RAM을 빌려 쓰는 기술(Page Out)을 사용하여 OOM(Out of Memory)을 방지합니다.

---

## 2. 성능 비교

| 방법                 | 베이스 모델 정밀도 | 메모리 요구량 (65B 기준) | 성능 손실       |
| :------------------- | :----------------- | :----------------------- | :-------------- |
| **Full Fine-tuning** | 16-bit (FP16)      | > 780 GB                 | 없음 (기준)     |
| **LoRA**             | 16-bit (FP16)      | > 120 GB                 | 거의 없음       |
| **QLoRA**            | **4-bit (Int4)**   | **< 48 GB**              | **무시할 수준** |

즉, QLoRA를 사용하면 수천만 원짜리 서버 장비 없이도 집에서 거대 모델을 튜닝할 수 있습니다.
