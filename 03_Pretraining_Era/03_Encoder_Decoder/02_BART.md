[< 상위 폴더로 이동](README.md)

# BART (Bidirectional and Auto-Regressive Transformers)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**BART**는 Facebook AI가 개발한 **인코더-디코더(Seq2Seq)** 모델입니다. BERT(인코더)의 양방향 이해 능력과 GPT(디코더)의 생성 능력을 결합했습니다.

### 특징

- **Denoising Autoencoder**: 입력 텍스트를 고의로 훼손(노이즈 추가)한 뒤, 원래 문장으로 복구하도록 학습합니다.
- **노이즈 종류**:
  - **Token Masking**: BERT처럼 단어 가리기.
  - **Sentence Permutation**: 문장 순서 섞기.
  - **Note**: T5가 Span Corruption에 집중했다면, BART는 문장 구조 자체를 복구하는 데 강점이 있어 **문서 요약(Summarization)** 태스크에서 주로 사용됩니다.
