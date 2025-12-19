[< 상위 폴더로 이동](README.md)

# 토큰화 (Tokenization: BPE & Subword)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**토큰화(Tokenization)**는 텍스트를 모델이 처리할 수 있는 기본 단위(Token)로 쪼개는 과정입니다. 현대 LLM은 단어(Word)나 문자(Char) 단위가 아닌, **서브워드(Subword)** 단위를 사용합니다.

### 주요 특징 (Key Characteristics)

- **OOV 문제 해결**: 모르는 단어(Out-Of-Vocabulary)가 나와도, 아는 부분(Subword)의 조합으로 처리할 수 있습니다. (예: `athleisure` $\to$ `ath` + `leisure`)
- **효율성**: 문자 단위보다 시퀀스 길이가 짧고, 단어 단위보다 어휘 집합(Vocab Size)이 작습니다.

---

## 2. 주요 알고리즘 (Algorithms)

### A. BPE (Byte Pair Encoding)

- **GPT-2, GPT-3, LLaMA**에서 사용.
- **원리**: 데이터에서 가장 빈번하게 등장하는 '문자 쌍(Char Pair)'을 반복적으로 병합하여 토큰 사전을 만듭니다.
- **예시**:
  1. 초기: `l`, `o`, `w`, `e`, `r`
  2. 빈도 조사: `e`와 `r`이 같이 많이 나오네? -> 병합 `er`
  3. 사전 추가: `er`
  4. 반복... -> `low`, `lower` 등이 사전에 등록됨.

### B. WordPiece

- **BERT**에서 사용.
- 빈도수 대신, 병합했을 때 '언어 모델의 우도(Likelihood)'를 가장 높이는 쌍을 선택합니다.

### C. SentencePiece

- Google이 개발. 공백(Space)도 하나의 문자로 취급하여, 띄어쓰기가 없는 언어나 다양한 언어에 범용적으로 적용 가능합니다.

---

## 3. 흐름 예시 (Flow Example)

### 입력

단어: `"unhappiness"`

### 처리 과정 (BPE)

사전에 `un`, `happy`, `ness`, `i` 가 있다고 가정.

1.  전체 단어 검색? $\to$ 사전 없음.
2.  쪼개기 시도.
    - `un` (있음)
    - `happipur` (??) $\to$ `happ` + `i` + `ness`
3.  **최종 토큰열**: `["un", "happi", "ness"]`

### 시각적 다이어그램

```mermaid
graph TD
    Raw["Raw Text: 'I am learning'"] --> Normalization[Normalization (Lower case, etc)]
    Normalization --> PreToken[Pre-tokenization (Split by space)]
    PreToken -- "['I', 'am', 'learning']" --> Model

    subgraph "BPE Merge Model"
    Model[Iterative Merging]
    Model --> Merged["['I', 'am', 'learn', 'ing']"]
    end

    Merged --> IDs["Token IDs: [8, 105, 4521, 23]"]
```
