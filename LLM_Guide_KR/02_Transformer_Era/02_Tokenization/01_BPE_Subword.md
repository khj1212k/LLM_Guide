[< 상위 폴더로 이동](README.md)

# 토크나이제이션 (BPE & Subword)

## 1. 상세 설명

### 정의

**토크나이제이션 (Tokenization)**은 텍스트를 모델을 위한 더 작은 단위(토큰)로 나누는 과정입니다. 최신 LLM은 단어 수준의 효율성과 문자 수준의 유연성의 균형을 맞춘 **서브워드 토크나이제이션 (Subword Tokenization)**을 사용합니다.

### 주요 특징

- **OOV 해결**: "알 수 없는(Unknown)" 단어를 아는 서브워드로 쪼개어 처리합니다 (예: `athleisure` $\to$ `ath` + `leisure`).
- **압축 (Compression)**: 자주 등장하는 단어는 하나의 토큰으로, 드문 단어는 여러 토큰으로 표현하여 텍스트를 최적으로 압축합니다.

---

## 2. 알고리즘 (BPE)

### A. BPE (Byte Pair Encoding)

**GPT-2, GPT-3, LLaMA**에서 사용됩니다. 가장 빈번하게 인접한 문자 쌍을 반복적으로 병합합니다.

**단계별 병합 알고리즘**:

1.  **초기화**: 모든 단어를 문자로 분할합니다. 단어 끝 기호 `</w>`를 추가합니다.
    - 말뭉치: `hug</w>` (10), `pug</w>` (5), `pun</w>` (12), `bun</w>` (4)
    - 어휘: `h, u, g, p, n, b, </w>`
2.  **쌍 빈도 수집**:
    - `u, g`: 10 + 5 = 15
    - `u, n`: 12 + 4 = 16 (가장 빈번!)
    - `h, u`: 10 ...
3.  **병합**: `(u, n)` $\to$ `un`으로 병합합니다.
    - 어휘 업데이트: `un` 추가.
    - 말뭉치 업데이트: `h, u, g` $\to$ `p, un</w>`, `b, un</w>`.
4.  **반복**: 어휘 크기가 제한(예: 32k, 50k)에 도달할 때까지 반복합니다.

### B. Byte-Level BPE (BBPE)

GPT-2는 **모든 유니코드 문자**를 처리하기 위해 이를 도입했습니다.

- 거대한 유니코드 문자(>100k)에 대해 BPE를 실행하는 대신, **바이트 (Bytes)** (UTF-8 바이너리, 크기 256) 수준에서 실행합니다.
- `<UNK>` 토큰 없이 모든 언어나 이모티콘에 대해 의미 있는 토큰을 구성할 수 있음을 보장합니다.

---

## 3. 비교

| 알고리즘          | 기본 단위   | 병합 기준         | 사용 모델               |
| :---------------- | :---------- | :---------------- | :---------------------- |
| **BPE**           | 문자        | 빈도              | GPT-2/3, LLaMA, RoBERTa |
| **WordPiece**     | 문자        | 우도 (Likelihood) | BERT, DistilBERT        |
| **SentencePiece** | 바이트/문자 | 로그 우도         | T5, ALBERT (언어 불문)  |
| **Unigram**       | 서브워드    | 확률 감소         | SentencePiece 기본값    |

### 시각화 다이어그램

```mermaid
graph TD
    subgraph "BPE Tokenization Process"
        direction TB

        %% Initial State
        subgraph "Step 0: Character Split"
            Raw["Word: 'hugging'"] --> Split["h, u, g, g, i, n, g"]
        end

        %% Iterations
        subgraph "Iterative Merging"
            Split --> Merge1["Merge 'u, g' → 'ug'<br>(Most frequent pair)"]
            Merge1 --> State1["h, ug, g, i, n, g"]

            State1 --> Merge2["Merge 'ug, g' → 'ugg'"]
            Merge2 --> State2["h, ugg, i, n, g"]

            State2 --> Merge3["Merge 'i, n' → 'in'"]
            Merge3 --> Final["h, ugg, in, g"]
        end

        %% Result
        Final --> Tokens["Final Tokens:<br>[h, ugg, in, g]"]
    end

    %% Styling
    style Raw fill:#e1f5fe,stroke:#0277bd
    style Final fill:#e8f5e9,stroke:#2e7d32
    style Tokens fill:#fff9c4,stroke:#fbc02d,stroke-width:2px
```

---

## 4. 구현 코드 (Python)

**BPE 병합** 로직의 최소 구현.

```python
import collections

def get_stats(vocab):
    pairs = collections.defaultdict(int)
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[symbols[i], symbols[i+1]] += freq
    return pairs

def merge_vocab(pair, v_in):
    v_out = {}
    bigram = ' '.join(pair)
    replacement = ''.join(pair)

    for word in v_in:
        # "u n"을 "un"으로 교체
        w_out = word.replace(bigram, replacement)
        v_out[w_out] = v_in[word]
    return v_out

# 초기 말뭉치 (단어 빈도)
# 'h u g </w>' : 10
vocab = {'h u g </w>': 10, 'p u g </w>': 5, 'p u n </w>': 12, 'b u n </w>': 4}

num_merges = 10
for i in range(num_merges):
    pairs = get_stats(vocab)
    if not pairs:
        break
    best = max(pairs, key=pairs.get)
    vocab = merge_vocab(best, vocab)
    print(f"Merge #{i+1}: {best} -> {''.join(best)}")
```

---

## 5. Engineering Insights

### 어휘 크기 트레이드오프

- **작은 어휘 (예: 30k)**: 임베딩 행렬의 파라미터가 적지만, 시퀀스가 길어집니다 (더 많이 쪼개짐). 에포크 당 학습이 느려집니다.
- **큰 어휘 (예: 100k - GPT-4)**: 시퀀스가 짧아집니다 (효율적인 압축), 하지만 임베딩 행렬이 거대해집니다 ($100k \times 4096 \approx 400MB$).
- **다국어 지원**: LLaMA-3는 비영어권 언어를 더 잘 지원하기 위해 어휘를 128k로 크게 늘렸습니다 (한국어 등의 시퀀스 길이를 줄임).

### 패딩 & 특수 토큰

- 항상 `<PAD>`, `<BOS>`, `<EOS>`를 주의해서 처리해야 합니다.
- 흔한 버그는 패딩 토큰을 잘못 마스킹하여 `NaN` 손실이 발생하는 것입니다.
