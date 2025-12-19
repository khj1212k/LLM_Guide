[< 상위 폴더로 이동](README.md)

# QLoRA (Quantized LoRA)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**QLoRA**는 LoRA에 **양자화(Quantization)**를 결합한 기법입니다. 기본 모델을 4비트(NF4)로 극도로 압축하여 메모리에 올린 뒤, 그 위에 LoRA 어댑터를 학습합니다.

### 역사 (History)

- **논문**: "QLoRA: Efficient Finetuning of Quantized LLMs" (Dettmers et al., 2023).
- **영향**: **65B 파라미터 모델을 단일 48GB GPU에서 튜닝**할 수 있게 하여, 학계와 개인 연구자들에게 거대 모델 연구의 문을 열어줌.

### 주요 특징 (Key Characteristics)

- **NF4 (4-bit NormalFloat)**: 가중치 분포를 고려한 최적화된 4비트 표현 방식.
- **Double Quantization**: 양자화 상수(Quantization Constants) 자체도 다시 양자화하여 추가 메모리 절약.
- **Paged Optimizer**: GPU 메모리 관리를 최적화하여 OOM(Out-of-Memory) 방지.

---

## 2. 메모리 비교

| 기법                        | LLaMA 65B 튜닝 시 필요 메모리    |
| :-------------------------- | :------------------------------- |
| **Full Fine-tuning (FP16)** | ~780 GB                          |
| **LoRA (FP16 Base)**        | ~130 GB                          |
| **QLoRA (NF4 Base)**        | **~48 GB** (단일 A100 80GB 가능) |

---

## 3. 시각적 다이어그램

```mermaid
graph TD
    Base[Base Model FP16] --> Quant[4-bit Quantization (NF4)]
    Quant --> FrozenBase[Frozen 4-bit Weights]

    FrozenBase --> LoRA[LoRA Adapters (FP16)]
    LoRA --> Training[Training in FP16 Precision]

    Training --> Merged[Merge Adapters Back]
```
