[< 상위 폴더로 이동](README.md)

# Mistral & Mixtral (Mistral AI)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**Mistral AI**는 효율성(Efficiency)에 집중하는 프랑스 스타트업입니다. **Mistral 7B**와 **Mixtral 8x7B (MoE)**가 대표작입니다.

---

## 2. MoE (Mixture of Experts) 작동 원리

**Mixtral 8x7B**는 **SMoE (Sparse Mixture of Experts)** 구조를 채택했습니다.

### A. Router (Gating Network)

각 토큰이 입력되면, `Router`가 8명의 전문가(Expert) 중 가장 적합한 2명을 고릅니다.
$$ G(x) = \text{Softmax}(\text{TopK}(x \cdot W_g, k=2)) $$

### B. Sparse Activation

선택된 전문가만 연산을 수행하고 그 결과를 가중 합(Weighted Sum)합니다.
$$ y = \sum\_{i \in TopK} G(x)\_i E_i(x) $$

- **총 파라미터**: 47B (모델 크기).
- **활성 파라미터**: 13B (토큰당 연산량).
- **장점**: 47B급의 지식을 가졌지만, 추론 속도는 13B 모델만큼 빠릅니다 (Llama 2 70B보다 빠르고 더 똑똑함).

---

## 3. Sliding Window Attention (Mistral 7B)

긴 문맥을 처리할 때, 모든 토큰을 다 보는 대신 **윈도우(창문)** 내의 토큰만 봅니다.

- **예시**: 윈도우 크기가 4096이라면, 현재 토큰은 과거 4096개만 참조(Attention)합니다.
- **계층적 효과**: 레이어를 거듭할수록 수용 영역(Receptive Field)이 넓어져서, 실제로는 윈도우보다 훨씬 긴 문맥도 파악할 수 있습니다 ($W \times L$).

```mermaid
graph LR
    Input[Token t] --> Router[Gating Router]

    subgraph "Experts Layer"
    E1[Expert 1: Math]
    E2[Expert 2: Code]
    E3[Expert 3: History]
    E8[...]
    end

    Router -- "Prob 0.8" --> E2
    Router -- "Prob 0.2" --> E1

    E2 --> WeightedSum
    E1 --> WeightedSum
    WeightedSum --> Output
```
