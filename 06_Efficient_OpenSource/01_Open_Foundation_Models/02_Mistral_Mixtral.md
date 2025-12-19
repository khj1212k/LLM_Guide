[< 상위 폴더로 이동](README.md)

# Mistral & Mixtral (Mistral AI)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**Mistral AI**는 DeepMind와 Meta 출신 연구자들이 프랑스에서 설립한 스타트업으로, **효율성(Efficiency)**에 극도로 집중한 모델들을 내놓고 있습니다.

### 주요 모델

1.  **Mistral 7B**: LLaMA 2 13B보다 뛰어나고 LLaMA 1 34B와도 경쟁하는 "작은 거인". 슬라이딩 윈도우 어텐션(Sliding Window Attention)을 사용하여 긴 문맥을 효율적으로 처리합니다.
2.  **Mixtral 8x7B**: **MoE(Mixture of Experts)** 아키텍처를 오픈소스 LLM에 성공적으로 도입한 최초의 사례. GPT-3.5보다 성능이 좋음.

---

## 2. MoE (Mixture of Experts) 작동 원리

Mixtral 8x7B는 총 47B 정도의 파라미터를 가지지만, 추론 시에는 토큰당 13B 정도만 사용합니다.

1.  **전문가 루팅 (Router)**: 각 토큰이 들어올 때마다, 8명의 전문가(Expert) 네트워크 중 가장 잘할 것 같은 2명을 선택합니다.
2.  **희소 활성화 (Sparse Activation)**: 선택된 전문가만 계산에 참여하므로, 모델 용량(Capacity)은 크지만 연산량(Compute)은 작습니다.
3.  **효과**: 7B 모델의 빠른 속도로 50B 모델 급의 지식을 뽐낼 수 있습니다.

### 시각적 다이어그램

```mermaid
graph LR
    Input[Input Token] --> Router

    subgraph "Experts (8 Experts)"
    E1[Expert 1]
    E2[Expert 2]
    E3[Expert 3]
    E8[...]
    end

    Router -- "Top-2 Choice" --> E1
    Router -- "Top-2 Choice" --> E3

    E1 --> Sum
    E3 --> Sum
    Sum --> Output
```
