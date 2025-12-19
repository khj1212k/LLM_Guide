[< 상위 폴더로 이동](README.md)

# Mistral & Mixtral (Mistral AI)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**Mistral AI**는 프랑스의 스타트업으로, DeepMind와 Meta 출신 연구자들이 설립했습니다. 작고 빠르지만 훨씬 큰 모델과 대등한 성능을 내는, **효율성의 정점**을 보여주는 모델을 만듭니다.

### 주요 모델

1.  **Mistral 7B (2023.09)**: 단 7B 파라미터로 LLaMA 2 (13B)를 능가. 코딩과 수학에서 특히 강력함. **Apache 2.0 라이센스**로 완전 자유롭게 사용 가능.
2.  **Mixtral 8x7B (2023.12)**: MoE(Mixture of Experts) 아키텍처를 사용. 총 47B 파라미터지만, 추론 시에는 12B만 활성화되어 빠르면서도 강력함. GPT-3.5급 성능.
3.  **Mistral Large**: 상용 API로 제공되는 최상위 모델. Claude/GPT-4와 경쟁.

---

## 2. Mixture of Experts (MoE)

### 개념

거대 모델을 여러 개의 작은 '전문가(Expert)' 모델로 나눕니다. 각 입력(토큰)에 대해, 라우터(Router)가 가장 적합한 2~3개의 전문가만 선택하여 처리합니다.

- **장점**: 전체 파라미터 대비 훨씬 빠른 추론 속도.
- **단점**: 모델 로딩 시 전체 용량은 여전히 필요 (VRAM 점유).

```mermaid
graph TD
    Input[Token Input] --> Router[Gating Network\n(Router)]
    Router -- Top-2 --> Expert1[Expert 1]
    Router -- Top-2 --> Expert3[Expert 3]

    Expert1 --> Merge[Weighted Sum]
    Expert3 --> Merge

    Merge --> Output[Output]

    style Expert1 fill:#f9f
    style Expert3 fill:#9f9
```
