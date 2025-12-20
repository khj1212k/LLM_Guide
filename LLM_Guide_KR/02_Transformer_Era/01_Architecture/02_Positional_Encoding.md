[< 상위 폴더로 이동](README.md)

# 포지셔널 인코딩 (Positional Encoding)

## 1. 상세 설명

### 정의

```mermaid
graph LR
    subgraph "Positional Encoding Injection"
        direction LR

        %% Components
        Token["Token ID<br>'Apple'"]
        Pos["Position Index<br>Pos: 1"]

        %% Embeddings
        subgraph "Embedding Lookup"
            Token --> Emb["Word Embedding<br>(Semantic Vector)"]
            Pos --> PE_Gen["PE Function / RoPE<br>(Position Vector)"]
        end

        %% Addition
        subgraph "Combination"
            Emb --> Plus((+))
            PE_Gen --> Plus
            Plus --> EncoderInput["Transformer Input<br>(Semantic + Positional)"]
        end
    end

    %% Styling
    style Emb fill:#fff9c4,stroke:#fbc02d
    style PE_Gen fill:#e1bee7,stroke:#8e24aa
    style Plus fill:#f5f5f5,stroke:#333,circle
```

**포지셔널 인코딩 (Positional Encoding)**은 본질적으로 순서를 따지지 않는(permutation-invariant) 트랜스포머에 토큰의 **상대적 또는 절대적 위치**에 대한 정보를 주입하는 것입니다.

### 유형

1.  **Sinusoidal (절대적)**: 고정된 사인/코사인 함수 (Original Transformer).
2.  **Learnable (절대적)**: 위치 임베딩을 학습 가능한 파라미터로 처리 (BERT, GPT-2).
3.  **RoPE (상대적)**: 임베딩 벡터를 회전시켜 상대적 거리를 인코딩 (LLaMA, PaLM의 표준).
4.  **ALiBi (상대적)**: 거리에 따라 어텐션 점수에 정적 편향(bias) 페널티를 추가.

---

## 2. 동작 원리

### A. Sinusoidal Encoding (Original)

서로 다른 주파수의 고정된 사인 및 코사인 파동을 더합니다.
$$ PE*{(pos, 2i)} = \sin(pos / 10000^{2i/d*{model}}) $$
$$ PE*{(pos, 2i+1)} = \cos(pos / 10000^{2i/d*{model}}) $$

- **특징**: 모델이 학습 중에 본 것보다 더 긴 시퀀스 길이로 외삽(extrapolate)할 수 있는 가능성을 제공합니다.

### B. RoPE (Rotary Positional Embedding)

대부분의 최신 LLM (LLaMA, Mistral)에서 사용됩니다. 벡터를 더하는 대신, 쿼리와 키 벡터를 **회전**시킵니다.

- **개념**: 내적 $q \cdot k$는 오직 상대적 거리 $m-n$에만 의존해야 합니다.
- **공식**:
  $$ \begin{pmatrix} x_1' \\ x_2' \end{pmatrix} = \begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} $$
- **장점**: 긴 컨텍스트 윈도우에 대해 더 나은 외삽 능력과 안정성을 제공합니다.

---

## 3. 비교표

| 방법           | 메커니즘           | 위치 유형  | 사용 모델                |
| :------------- | :----------------- | :--------- | :----------------------- |
| **Sinusoidal** | 사인/코사인 더하기 | 절대적     | Transformer (2017)       |
| **Learnable**  | 학습된 파라미터    | 절대적     | BERT, GPT-2              |
| **RoPE**       | **벡터 회전**      | **상대적** | **LLaMA, PaLM, Mistral** |
| **ALiBi**      | 어텐션 편향        | 상대적     | BLOOM, MPT               |

---

## 4. 구현 코드 (PyTorch)

**RoPE (Rotary Positional Embedding)**의 표준 구현.

```python
import torch

def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    # 주파수 계산: 1 / theta^(2i/dim)
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)  # 위치 (0 to end)

    # 외적(Outer product)을 통해 (pos, freq) 조합 생성
    freqs = torch.outer(t, freqs).float()  # (Seq_Len, Dim/2)

    # 복소수를 위한 극형식: exp(i * m * theta)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # Complex64
    return freqs_cis

def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor):
    # 복소수로 형태 변환: (B, L, H, D) -> (B, L, H, D/2) complex
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    # 회전 브로드캐스팅
    freqs_cis = freqs_cis[0:xq.shape[1]].view(1, xq.shape[1], 1, -1) # (1, L, 1, D/2)

    # 회전: 복소수 공간에서의 요소별 곱셈
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)

    return xq_out.type_as(xq), xk_out.type_as(xk)
```

---

## 5. Engineering Insights

### 외삽 능력 (Extrapolation Ability)

- LLaMA 1과 같이 2k 컨텍스트에서 학습된 모델도 **NTK-Aware Scaling**을 사용하여 4k 컨텍스트 추론에서 작동할 수 있습니다.
- **RoPE Scaling**: 위치 인덱스를 보간(예: 위치 2048을 1024로 취급)함으로써, 전체 재학습 없이 학습된 용량을 더 긴 컨텍스트로 "확장"할 수 있습니다.

### 표준 Theta 값

- LLaMA 1/2는 `theta = 10000`을 사용했습니다.
- LLaMA 3 / CodeLlama는 100k+ 컨텍스트 윈도우를 지원하기 위해 훨씬 더 큰 `theta` (예: 500,000 또는 1,000,000)를 사용합니다 (먼 토큰에 대해 더 낮은 주파수를 처리하기 위함).
